# # A walking ant with a random start
#
# The ant is a standard robot of reinforcement learning: a round body on four legs with
# two joints each. Here it learns a repertoire of gaits, one for every place it can walk to
# in five seconds, each with as little effort as possible. The idea is that of Cully et al.
# (2015, "Robots that can adapt like animals", Nature 521), and the physics is simulated by
# [MuJoCo](https://mujoco.org) through [MuJoCo.jl](https://github.com/JamieMair/MuJoCo.jl).
# It is a simplified form of the benchmark "ant omni": the body is the same, but the joints
# have position servos instead of torque motors, and a gait is a short vector instead of a
# neural network, so the numbers cannot be compared with published ones.
#
# The ant never starts in exactly the same position: every joint is a little off, and the
# body already moves a little. The same gait therefore ends in a different place every time,
# and one lucky run says little about a gait. MAP-Elites with low spread (MELS; Mace et al.,
# 2023) is made for this: it runs every gait several times and prefers the ones that keep
# ending in the same place.
#
# The example has its own project, so that MuJoCo is installed only for it. Set up once, from
# the repository root:
#
#     julia --project=examples/ant -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
#
# Run, with as many threads as you can spare:
#
#     julia --project=examples/ant --threads=auto examples/ant/ant.jl

using MuJoCo: MuJoCo, init_data, load_model, mj_step, reset!
using QualityDiversity
using QualityDiversity: cell_index, elites, evaluate
using Random: AbstractRNG, Xoshiro
using Statistics: mean

# ## The robot
#
# `ant.xml` describes the body. A MuJoCo `Model` is constant and all threads share it; a
# `Data` holds the state of one simulation, so two threads must never use the same one. The
# pool below has one for every thread: a simulation borrows a `Data` and returns it, also
# when it fails.

const MODEL = load_model(joinpath(@__DIR__, "ant.xml"))
const POOL = Channel{MuJoCo.Data}(Threads.nthreads())
foreach(_ -> put!(POOL, init_data(MODEL)), 1:Threads.nthreads())

function with_data(f)
    data = take!(POOL)
    try
        return f(data)
    finally
        put!(POOL, data)
    end
end

# ## The gait
#
# Every leg has a hip, which swings it back and forth, and an ankle, which lifts the foot. A
# servo drives each joint toward a target angle that swings around the middle of its range
# once per second. The genotype has two numbers per joint, 16 in all:
#
# - the amplitude `θ[2j-1]`, how far the joint swings, as a fraction of half its range;
# - the phase `θ[2j]`, when it swings, in half turns: joints whose phases differ by 1
#   alternate.
#
# A leg pushes the body when its foot is on the ground while the hip swings back, so the
# timing of hip and ankle decides which way a leg pushes, and the timing of the legs whether
# they work together.
#
# The gait does not look at the state of the robot, so it cannot correct a bad start. The
# servos soon bring the joints back into the rhythm, but a small turn during the first steps
# stays, and leads the ant further astray the farther it walks. Some gaits are less sensitive
# to this than others.

const N_JOINTS = 8
const MIDDLE = deg2rad.([0, 50, 0, -50, 0, -50, 0, 50])
const HALF_RANGE = deg2rad.([30, 20, 30, 20, 30, 20, 30, 20])

target(θ, j, t, amplitude) = MIDDLE[j] + HALF_RANGE[j] * clamp(amplitude, -1, 1) * sin(2π * t + π * θ[2j])

rhythm(θ, j, place) = θ[2j-1]

random_gait(rng::AbstractRNG) = 2 .* rand(rng, 2 * N_JOINTS) .- 1

# ## The random start
#
# Every joint starts up to 0.2 rad (11°) away from its middle, and every velocity is normal
# with standard deviation 0.2. In `qpos` the first seven entries are the position and
# orientation of the body, and the joints follow. The ant faces along the x axis, unless
# `turn` is positive: then it faces a random direction up to `turn` radians away from it.

const START_NOISE = 0.2

function random_start!(rng, data; turn=0.0)
    reset!(MODEL, data)
    q, v = data.qpos, data.qvel
    for j in 1:N_JOINTS
        q[7+j] = MIDDLE[j] + START_NOISE * (2 * rand(rng) - 1)
    end
    for i in eachindex(v)
        v[i] = START_NOISE * randn(rng)
    end
    if turn > 0
        ψ = turn * (2 * rand(rng) - 1)
        q[4], q[7] = cos(ψ / 2), sin(ψ / 2)
    end
    return data
end

# ## One run
#
# A run lasts 5 seconds: 100 control steps of 5 physics steps. The descriptor is the place
# where the body ends, in meters from the start. The fitness is minus the effort, the mean
# square of the forces of the servos. An ant that tilts by more than 60° has fallen; its run
# ends there, with a fitness far below that of any walk. `amplitude` gives the amplitude of a
# joint from the gait and the place of the ant: its position and heading. The rhythm ignores
# the place. `observe` is called after every control step, which the drawings below use.

const N_STEPS = 100
const FALLEN = -100.0

## The angle of the body around the vertical axis, from its quaternion.
heading(q) = atan(2 * (q[4] * q[7] + q[5] * q[6]), 1 - 2 * (q[6]^2 + q[7]^2))

function walk(rng::AbstractRNG, θ; amplitude=rhythm, turn=0.0, observe=Returns(nothing))
    return with_data() do data
        random_start!(rng, data; turn)
        q, control, force = data.qpos, data.ctrl, data.actuator_force
        effort = 0.0
        for _ in 1:N_STEPS
            place = (q[1] / 2, q[2] / 2, heading(q))
            for j in 1:N_JOINTS
                control[j] = target(θ, j, data.time, amplitude(θ, j, place))
            end
            for _ in 1:5
                mj_step(MODEL, data)
            end
            effort += sum(abs2, force) / N_JOINTS
            observe(data)
            ## The cosine of the tilt, from the quaternion of the body.
            upright = 1 - 2 * (q[5]^2 + q[6]^2)
            upright > 0.5 || return (FALLEN, (q[1], q[2]))
        end
        return (-effort / N_STEPS, (q[1], q[2]))
    end
end

# `walk` draws its random numbers from the generator it is given, so it is a
# [`StochasticQDProblem`](@ref), and a run is reproducible from its seed whatever the number
# of threads.

problem = StochasticQDProblem(walk; init=random_gait, bounds=((-4, 4), (-4, 4)))
nothing #hide

# ## MAP-Elites and MELS
#
# Both algorithms get the same grid of cells of 33 cm, the same variation and the same
# number of simulated walks. MAP-Elites walks every gait once and believes the result. MELS
# walks every gait 10 times, puts it in the cell where it ends most often, and replaces the
# elite of a cell only by a gait with less effort and no larger spread.

settings = (; dims=(24, 24), batch_size=128, variation=IsoLineVariation(0.05, 0.2))
budget = 30_000

once = solve(problem, MAPElites(problem; settings...); budget, rng=Xoshiro(1)).archive

sampled = SampledSpread(problem; n_samples=10)
mels = solve(sampled, MELS(sampled; settings...); budget, rng=Xoshiro(1)).archive

(once=length(once), mels=length(mels))

# ## Which gaits keep their promise?
#
# MAP-Elites fills more cells. But a cell of the archive is a promise: this gait brings you
# there. To test it, every elite walks 40 more times from new random starts, and we count how
# often it ends in its own cell.

function reliability(archive, problem; n=40)
    gaits = collect(elites(archive))
    rate = zeros(length(gaits))
    Threads.@threads for i in eachindex(gaits)
        θ, ev = gaits[i]
        home = cell_index(archive, ev.descriptor)
        rng = Xoshiro(1_000 + i)
        rate[i] = count(_ -> cell_index(archive, evaluate(rng, problem, θ).descriptor) == home, 1:n) / n
    end
    return gaits, rate
end

gaits_once, rate_once = reliability(once, problem)
gaits_mels, rate_mels = reliability(mels, problem)

summarize(rate) = (cells=length(rate), mean_rate=round(mean(rate); digits=2), reliable=count(>=(0.5), rate))
(once=summarize(rate_once), mels=summarize(rate_mels))

# `reliable` counts the cells whose gait ends there in at least half of the new walks. MELS
# claims fewer cells, and more of them are true.

using CairoMakie

function draw_reliability!(ax, gaits, rate)
    places = [Point2f(ev.descriptor) for (_, ev) in gaits]
    ## The centers of the cells of 1/3 m; a gait that ends outside the grid has an edge cell.
    centers = [Point2f((clamp.(floor.(p .* 3), -12, 11) .+ 0.5) ./ 3) for p in places]
    return scatter!(ax, centers; color=rate, colorrange=(0, 1), marker=Rect, markersize=1 / 3, markerspace=:data)
end

function compare_reliability(results)
    fig = Figure(size=(860, 440))
    for (k, (name, gaits, rate)) in enumerate(results)
        ax = Axis(fig[1, k]; title="$name: $(count(>=(0.5), rate)) reliable of $(length(rate)) cells",
                  xlabel="x (m)", ylabel="y (m)", aspect=DataAspect(), limits=(-4, 4, -4, 4))
        draw_reliability!(ax, gaits, rate)
    end
    Colorbar(fig[1, 3]; colorrange=(0, 1), label="share of new walks that end in the cell")
    return fig
end

fig = compare_reliability((("MAP-Elites", gaits_once, rate_once), ("MELS", gaits_mels, rate_mels)))
save(joinpath(@__DIR__, "ant_reliability.png"), fig) #src
fig #md

# ## Walking the repertoire
#
# With the archive of MELS the ant can be sent somewhere: we ask for a gait in each of twelve
# directions, the elite that ends nearest to a point 2 m away. Each walks 15 times from new
# starts, seen from above; the crosses mark the places asked for.

function path(rng, θ; kwargs...)
    points = [Point2f(0, 0)]
    walk(rng, θ; observe=data -> push!(points, Point2f(data.qpos[1], data.qpos[2])), kwargs...)
    return points
end

goals = [2 .* Point2f(cospi(a), sinpi(a)) for a in range(0, 2; length=13)[1:12]]
nearest(gaits, goal) = argmin(((_, ev),) -> hypot((Point2f(ev.descriptor) - goal)...), gaits)[1]

function draw_paths!(position, gaits; title="", kwargs...)
    ax = Axis(position; title, xlabel="x (m)", ylabel="y (m)", aspect=DataAspect(), limits=(-3, 3, -3, 3))
    for (g, goal) in enumerate(goals)
        θ, color = nearest(gaits, goal), Makie.wong_colors()[mod1(g, 7)]
        for seed in 1:15
            points = path(Xoshiro(seed), θ; kwargs...)
            lines!(ax, points; color=(color, 0.4), linewidth=1)
            scatter!(ax, points[end]; color, markersize=5)
        end
    end
    scatter!(ax, goals; marker=:xcross, color=:black, markersize=11)
    return ax
end

fig = Figure(size=(560, 560))
draw_paths!(fig[1, 1], gaits_mels)
save(joinpath(@__DIR__, "ant_paths.png"), fig) #src
fig #md

# ## A gait from above
#
# The reliable gait of MELS that walks farthest, drawn once per second, from dark
# to light. A leg is a line from the body to its knee and on to the tip of its foot.

reliable = [i for i in eachindex(rate_mels) if rate_mels[i] >= 0.5]
θ, ev = gaits_mels[argmax(i -> hypot(gaits_mels[i][2].descriptor...), reliable)]

## MuJoCo numbers the world 1 and the torso 2; three bodies per leg follow, the last its shin,
## whose origin is the knee.
const KNEES = [5, 8, 11, 14]

frames = Tuple{Point2f,Vector{Point2f},Vector{Point2f}}[]
walk(Xoshiro(1), θ; observe=function (data)
    top(positions, i) = Point2f(positions[i, 1], positions[i, 2])
    push!(frames, (Point2f(data.qpos[1], data.qpos[2]), [top(data.xpos, i) for i in KNEES],
                   [top(data.site_xpos, i) for i in 1:4]))
end)

fig = Figure(size=(700, 560))
ax = Axis(fig[1, 1]; xlabel="x (m)", ylabel="y (m)", aspect=DataAspect())
lines!(ax, first.(frames); color=:gray60)
shown = [1; 20:20:N_STEPS]
for (k, i) in enumerate(shown)
    body, knees, feet = frames[i]
    color = cgrad(:viridis)[0.85 * (k - 1) / (length(shown) - 1)]
    for (knee, foot) in zip(knees, feet)
        lines!(ax, [body, knee, foot]; color, linewidth=7, linecap=:round, joinstyle=:round)
    end
    scatter!(ax, body; color, markersize=0.5, markerspace=:data)
end
save(joinpath(@__DIR__, "ant_gait.png"), fig) #src
fig #md

# ## A harder start
#
# Now the ant also starts facing a random direction, up to 20° to either side. A rhythm has
# no answer to that: the whole path turns with the ant. So we give the ant a sense of place.
# The amplitude of every joint now depends on where the body is and which way it faces, with
# three more numbers per joint, 40 in all. To steer, a walker takes larger steps on one side
# than on the other, which is why the place changes the amplitudes. The genotype has five
# numbers for each of the eight joints:
#
# | number | meaning |
# |:--|:--|
# | amplitude `θ[2j-1]` | how far the joint swings at the start, facing straight ahead |
# | phase `θ[2j]` | when it swings, compared to the other joints |
# | three gains, from `θ[17]` on | how much the amplitude changes with x, y and the heading |
#
# The search finds the gains, which stay the same during a walk; with all gains zero the gait
# is a rhythm again. The controller is this small because it is told its position and
# heading. The example of the deceptive maze evolves the weights of a neural network that
# reads the sensors of its robot.

const TURN = deg2rad(20)

function steered(θ, j, place)
    k = 2 * N_JOINTS + 3 * (j - 1)
    return θ[2j-1] + θ[k+1] * place[1] + θ[k+2] * place[2] + θ[k+3] * place[3]
end

random_steered(rng) = [random_gait(rng); 0.5 .* randn(rng, 3 * N_JOINTS)]

function repertoire(amplitude, init)
    prob = StochasticQDProblem((rng, θ) -> walk(rng, θ; amplitude, turn=TURN);
                               init, bounds=((-4, 4), (-4, 4)))
    sampled = SampledSpread(prob; n_samples=10)
    archive = solve(sampled, MELS(sampled; settings...); budget, rng=Xoshiro(1)).archive
    return reliability(archive, prob)
end

gaits_blind, rate_blind = repertoire(rhythm, random_gait)
gaits_steered, rate_steered = repertoire(steered, random_steered)
(blind=summarize(rate_blind), steered=summarize(rate_steered))

# Both are MELS with the same budget. The search has more than twice as many numbers to find
# for the ant that steers, and still finds many more gaits that work.

fig = compare_reliability((("Rhythm only", gaits_blind, rate_blind), ("With steering", gaits_steered, rate_steered)))
save(joinpath(@__DIR__, "ant_steering_reliability.png"), fig) #src
fig #md

# The paths show why: the rhythm fans out, while the ant that steers bends most of its paths
# back toward the goal.

fig = Figure(size=(860, 460))
draw_paths!(fig[1, 1], gaits_blind; title="Rhythm only", turn=TURN)
draw_paths!(fig[1, 2], gaits_steered; title="With steering", amplitude=steered, turn=TURN)
save(joinpath(@__DIR__, "ant_steering_paths.png"), fig) #src
fig #md
