# The figures of `ant.jl`, which includes this file. The functions simulate
# gaits with its `walk`.

using CairoMakie

function save_figure(name, fig)
    file = joinpath(@__DIR__, name)
    save(file, fig)
    println("  figure: ", file)
    return nothing
end

# ## Reliability
#
# One panel per archive: every cell colored by how often its gait ends there. `results` holds
# a `(name, gaits, rate)` for each panel.

function plot_reliability(results)
    fig = Figure(size=(860, 440))
    for (k, (name, gaits, rate)) in enumerate(results)
        ax = Axis(fig[1, k]; title="$name: $(count(>=(0.5), rate)) reliable of $(length(rate)) cells",
                  xlabel="x (m)", ylabel="y (m)", aspect=DataAspect(), limits=(-4, 4, -4, 4))
        # The centers of the cells of 1/3 m; a gait that ends outside the grid has an edge cell.
        centers = [Point2f((clamp.(floor.(ev.descriptor .* 3), -12, 11) .+ 0.5) ./ 3) for (_, ev) in gaits]
        scatter!(ax, centers; color=rate, colorrange=(0, 1), marker=Rect, markersize=1 / 3, markerspace=:data)
    end
    Colorbar(fig[1, length(results)+1]; colorrange=(0, 1), label="share of new walks that end in the cell")
    return fig
end

# ## Paths
#
# Twelve goals on a circle of 2 m. For each, the elite that ends nearest to it walks 15 times
# from new starts, seen from above; the crosses mark the goals. `panels` holds a
# `(title, gaits, options)` for each panel, with `options` the keywords of `walk`.

const GOALS = [2 .* Point2f(cospi(a), sinpi(a)) for a in range(0, 2; length=13)[1:12]]

nearest(gaits, goal) = argmin(((_, ev),) -> hypot((Point2f(ev.descriptor) - goal)...), gaits)[1]

function path(rng, θ; options...)
    points = [Point2f(0, 0)]
    walk(rng, θ; observe=data -> push!(points, Point2f(data.qpos[1], data.qpos[2])), options...)
    return points
end

function plot_paths(panels)
    fig = Figure(size=(20 + 440 * length(panels), 460))
    for (k, (title, gaits, options)) in enumerate(panels)
        ax = Axis(fig[1, k]; title, xlabel="x (m)", ylabel="y (m)", aspect=DataAspect(), limits=(-3, 3, -3, 3))
        for (g, goal) in enumerate(GOALS)
            θ, color = nearest(gaits, goal), Makie.wong_colors()[mod1(g, 7)]
            for seed in 1:15
                points = path(Xoshiro(seed), θ; options...)
                lines!(ax, points; color=(color, 0.4), linewidth=1)
                scatter!(ax, points[end]; color, markersize=5)
            end
        end
        scatter!(ax, GOALS; marker=:xcross, color=:black, markersize=11)
    end
    return fig
end

# ## A gait from above
#
# One walk, drawn once per second, from dark to light. A leg is a line from the body to its
# knee and on to the tip of its foot.

# MuJoCo numbers the world 1 and the torso 2; three bodies per leg follow, the last its shin,
# whose origin is the knee.
const KNEES = [5, 8, 11, 14]

function plot_gait(θ)
    top(positions, i) = Point2f(positions[i, 1], positions[i, 2])
    frames = Tuple{Point2f,Vector{Point2f},Vector{Point2f}}[]
    walk(Xoshiro(1), θ; observe=data -> push!(frames,
        (Point2f(data.qpos[1], data.qpos[2]), [top(data.xpos, i) for i in KNEES], [top(data.site_xpos, i) for i in 1:4])))

    fig = Figure(size=(700, 560))
    ax = Axis(fig[1, 1]; xlabel="x (m)", ylabel="y (m)", aspect=DataAspect())
    lines!(ax, first.(frames); color=:gray60)
    shown = [1; 20:20:length(frames)]
    for (k, i) in enumerate(shown)
        body, knees, feet = frames[i]
        color = cgrad(:viridis)[0.85 * (k - 1) / max(length(shown) - 1, 1)]
        for (knee, foot) in zip(knees, feet)
            lines!(ax, [body, knee, foot]; color, linewidth=7, linecap=:round, joinstyle=:round)
        end
        scatter!(ax, body; color, markersize=0.5, markerspace=:data)
    end
    return fig
end
