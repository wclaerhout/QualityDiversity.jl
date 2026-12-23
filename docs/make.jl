# Build the documentation: julia --project=docs docs/make.jl
using Documenter
using Literate
using QualityDiversity
using CairoMakie
CairoMakie.activate!(type="png")
using KernelAbstractions
using Tables

# The Makie and Tables extensions have docstrings of their own, which the API reference shows.
const QualityDiversityMakieExt = Base.get_extension(QualityDiversity, :QualityDiversityMakieExt)
const QualityDiversityTablesExt = Base.get_extension(QualityDiversity, :QualityDiversityTablesExt)

const EXAMPLES = joinpath(@__DIR__, "..", "examples")
const GENERATED = joinpath(@__DIR__, "src", "tutorials")

# The tutorials are the scripts in examples/, turned into pages by Literate, so the code
# in the documentation is the code that runs.
const TUTORIALS = ["rastrigin_tutorial.jl", "graphs.jl", "noisy.jl", "mome.jl", "heatmap.jl"]
const EXTRA_EXAMPLES = ["colours.jl", "attractors.jl", "arm.jl", "maze.jl"]

rm(GENERATED; force=true, recursive=true)
for file in [TUTORIALS; EXTRA_EXAMPLES]
    Literate.markdown(joinpath(EXAMPLES, file), GENERATED; documenter=true, credit=false)
end

# The ant needs MuJoCo and minutes of simulation, so its page shows the code without running
# it. The figures in src/assets/ant/ are those the script saves; copy them again when a change
# to the example changes them.
function show_saved_figures(page)
    return replace(page, r"^````julia\n.*?^````$"ms => function (block)
        images = ["![$(replace(m[1], '_' => ' '))](../assets/ant/$(m[1]).png)"
                  for m in eachmatch(r"save_figure\(\"(\w+)\.png\"", block)]
        return join([block; images], "\n\n")
    end)
end
Literate.markdown(joinpath(EXAMPLES, "ant", "ant.jl"), GENERATED; documenter=true, credit=false,
                  codefence="````julia" => "````", postprocess=show_saved_figures)

makedocs(;
    sitename="QualityDiversity.jl",
    modules=[QualityDiversity, QualityDiversityMakieExt, QualityDiversityTablesExt],
    authors="Ward Claerhout",
    format=Documenter.HTML(;
        prettyurls=get(ENV, "CI", "false") == "true",
        canonical="https://wclaerhout.github.io/QualityDiversity.jl",
        edit_link="main",
        assets=["assets/favicon.ico"],
        size_threshold_warn=200 * 1024,
        size_threshold=400 * 1024,
    ),
    checkdocs=:public,
    pages=[
        "Home" => "index.md",
        "Tutorials" => ["tutorials/$(splitext(file)[1]).md" for file in TUTORIALS],
        "Guide" => [
            "guide/concepts.md",
            "guide/algorithms.md",
            "guide/extending.md",
            "guide/gpu.md",
            "guide/comparison.md",
            "guide/verification.md",
        ],
        "API reference" => [
            "api/problems.md",
            "api/archives.md",
            "api/variation.md",
            "api/emitters.md",
            "api/algorithms.md",
            "api/metrics.md",
            "api/device.md",
            "api/testing.md",
        ],
        # The menu shows only the overview page, which links to every example.
        hide("Extra examples" => "extra_examples.md",
             ["tutorials/$(splitext(file)[1]).md" for file in [EXTRA_EXAMPLES; "ant.jl"]]),
    ],
)

deploydocs(; repo="github.com/wclaerhout/QualityDiversity.jl.git", devbranch="main", push_preview=false)
