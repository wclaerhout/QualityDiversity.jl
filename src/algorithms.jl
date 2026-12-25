"""
    MAPElites(prob; dims, bounds=nothing, batch_size=64, variation=GaussianMutation(0.1),
              emitter=VariationEmitter, genotype=default_genotype(prob), fitness=Float64,
              outside=ClampOutside(), phenotype=Nothing, device=nothing) -> QDAlgorithm

MAP-Elites (Mouret and Clune, 2015): the original quality-diversity algorithm. It keeps
the best solution found in each cell of descriptor space, and every round varies elites
chosen uniformly at random to fill empty cells or improve occupied ones.

Here one [`VariationEmitter`](@ref) makes `batch_size` children per round with
`variation`, a mutation such as [`GaussianMutation`](@ref) or a crossover such as
[`IsoLineVariation`](@ref). `emitter` is the type of the emitter, built as
`emitter(variation; batch_size)`: `emitter=ParallelVariationEmitter` makes the children of
a batch in parallel (see [`ParallelVariationEmitter`](@ref)), which pays off when `vary` is
slow.

The archive follows the problem's descriptor space. With `descriptor_bounds` it is a
[`GridArchive`](@ref) with `dims` cells along each dimension over `bounds`, by default
the problem's; `dims` is required. With
[`descriptor_categories`](@ref QualityDiversity.descriptor_categories) it is a
[`CategoricalArchive`](@ref) with one cell for each combination of categories, and
`dims` and `bounds` are an error. For any other archive, such as a [`CVTArchive`](@ref),
build it and pass it to `MAPElites(archive)`.

A descriptor outside the bounds goes to the nearest cell, as in pyribs and QDax, so a
random initial population never stops a run; `outside=ThrowOutside()` catches a
descriptor function that does not match its bounds. A category has no nearest cell, so
with categories the default is `ThrowOutside()`. `phenotype` is the type of the
phenotype the problem returns, if any, and `genotype` the type of the stored genotypes,
by default that of `random_solution` (see
[`default_genotype`](@ref QualityDiversity.default_genotype)).

Everything runs on the host unless `device` names an array type, such as `CuArray`:
then the archive is a [`DeviceGridArchive`](@ref) and the emitter a
[`DeviceVariationEmitter`](@ref), so variation, evaluation and insertion stay on the
device. This needs a problem with `descriptor_bounds`, real-vector genotypes, no
phenotype, a `variation` the device emitter supports, and the default `emitter`.

# Example

```julia
prob = QualityDiversity.Benchmarks.Rastrigin(10)
result = solve(prob, MAPElites(prob; dims=(20, 20)); budget=100_000, rng=Xoshiro(1))
coverage(result.archive)
```
"""
function MAPElites(prob::AbstractQDProblem; dims::Union{Tuple,Nothing}=nothing,
                   bounds::Union{Tuple,Nothing}=nothing,
                   batch_size::Integer=64,
                   variation::AbstractVariation=GaussianMutation(0.1),
                   emitter::Type{E}=VariationEmitter,
                   genotype::Type=default_genotype(prob),
                   fitness::Type{<:Real}=Float64,
                   outside::OutsidePolicy=default_outside(prob),
                   phenotype::Type=Nothing,
                   device::Union{Type,Nothing}=nothing) where {E<:AbstractEmitter}
    archive = map_elites_archive(device, descriptor_space(prob), prob, dims, bounds, genotype, fitness,
                                 outside, phenotype)
    return variation_algorithm(archive, emitter; batch_size, variation)
end

# The `outside` policy of the algorithm constructors. Bounds, a tuple of (lo, hi) pairs,
# clamp a descriptor to the nearest cell, as pyribs and QDax do; categories have no
# nearest cell, so a descriptor outside them throws by default.
default_outside(prob::AbstractQDProblem) = space_default_outside(descriptor_space(prob))
space_default_outside(::Tuple) = ClampOutside()
space_default_outside(::DescriptorCategories) = ThrowOutside()

# The archive of `MAPElites(prob; ...)`: a grid over the descriptor bounds, on the host or
# on `device`, or a CategoricalArchive for a problem with descriptor categories.
function map_elites_archive(device, ::Tuple, prob, dims, bounds, genotype, fitness, outside, phenotype)
    dims === nothing &&
        throw(ArgumentError("dims is required for a problem with descriptor_bounds: pass the number of cells along each dimension, e.g. dims=(20, 20)"))
    return grid_archive(prob; dims, bounds, genotype, fitness, outside, phenotype, device)
end

function map_elites_archive(::Nothing, ::DescriptorCategories, prob, dims, bounds, genotype, fitness, outside, phenotype)
    (dims === nothing && bounds === nothing) ||
        throw(ArgumentError("dims and bounds do not apply to a problem with descriptor_categories; its cells are the combinations of categories"))
    return CategoricalArchive(prob; genotype, fitness, outside, phenotype)
end

function map_elites_archive(::Type, ::DescriptorCategories, prob, dims, bounds, genotype, fitness, outside, phenotype)
    throw(ArgumentError("device does not apply to a problem with descriptor_categories: a CategoricalArchive runs on the host only, so leave out device"))
end

# The grid of the `(prob; ...)` constructors over `bounds`, by default those of the
# problem: a GridArchive, or with `device` an array type a DeviceGridArchive in arrays
# of that type, which stores no phenotypes.
function grid_archive(prob; dims, bounds, genotype, fitness, outside, phenotype, device=nothing)
    return grid_archive(device, prob, dims, problem_bounds(prob, bounds), genotype, fitness, outside, phenotype)
end

grid_archive(::Nothing, prob, dims, bounds, genotype, fitness, outside, phenotype) =
    GridArchive(prob; dims, bounds, genotype, fitness, outside, phenotype)

function grid_archive(device::Type, prob, dims, bounds, genotype, fitness, outside, phenotype)
    phenotype === Nothing ||
        throw(ArgumentError("a DeviceGridArchive stores no phenotypes; build it without phenotype"))
    return DeviceGridArchive(prob; dims, device, bounds, genotype, fitness, outside)
end

# `archive` with one emitter of type `emitter` that applies `variation`, or a
# DeviceVariationEmitter for an archive on a device. The type is a positional argument
# with a type parameter: a keyword would hold it as a `UnionAll`, and the emitter type of
# the algorithm would not be inferred.
variation_algorithm(archive::AbstractArchive, ::Type{E}; batch_size, variation) where {E<:AbstractEmitter} =
    QDAlgorithm(archive, (E(variation; batch_size),))

variation_algorithm(archive::DeviceCellArchive, ::Type{E}; batch_size, variation) where {E<:AbstractEmitter} =
    QDAlgorithm(archive, (device_variation_emitter(E, variation, batch_size),))

device_variation_emitter(::Type{VariationEmitter}, variation, batch_size) =
    DeviceVariationEmitter(variation; batch_size)

function device_variation_emitter(emitter::Type, variation, batch_size)
    throw(ArgumentError("an archive on a device makes its children with a DeviceVariationEmitter, so emitter=$emitter does not apply; leave emitter at its default"))
end

# The threshold and density archives take a floating-point fitness; the constructors
# that wrap one say so before they build the grid.
function check_float_fitness(fitness::Type, what)
    fitness <: AbstractFloat ||
        throw(ArgumentError("a $what needs a floating-point fitness type such as Float64, got $fitness"))
    return nothing
end

# `n_emitters` emitters made by `make`, as the tuple that QDAlgorithm takes.
function emitter_tuple(make, n_emitters::Integer)
    n_emitters >= 1 || throw(ArgumentError("n_emitters must be at least 1, got $n_emitters"))
    return Tuple(make() for _ in 1:n_emitters)
end

"""
    MAPElites(archive::AbstractArchive; batch_size=64, variation=GaussianMutation(0.1),
              emitter=VariationEmitter) -> QDAlgorithm

The same algorithm as `MAPElites(prob; dims)`, but
with an archive you build yourself. That form builds a [`GridArchive`](@ref), a
[`CategoricalArchive`](@ref) or a [`DeviceGridArchive`](@ref); use this one for any other
archive, such as a [`CVTArchive`](@ref), a [`SlidingBoundariesArchive`](@ref), an
[`UnstructuredArchive`](@ref) or a [`DeviceCVTArchive`](@ref), or for one of those three
with settings its keywords do not cover.

`archive` gets one [`VariationEmitter`](@ref) that applies `variation` to `batch_size`
children per round, or a [`DeviceVariationEmitter`](@ref) for a
[`DeviceCellArchive`](@ref). `emitter` is the type of the emitter on the host, as for
`MAPElites(prob; dims)`. The archive keeps its own settings, including `outside`:
archives built directly throw for a descriptor outside their bounds unless given
`outside=ClampOutside()`, where `MAPElites(prob; dims)` clamps by default.

# Example

```julia
prob = QualityDiversity.Benchmarks.Rastrigin(10)
archive = CVTArchive(prob; cells=500, rng=Xoshiro(1))
result = solve(prob, MAPElites(archive); budget=100_000, rng=Xoshiro(2))
```
"""
function MAPElites(archive::AbstractArchive; batch_size::Integer=64,
                   variation::AbstractVariation=GaussianMutation(0.1),
                   emitter::Type{E}=VariationEmitter) where {E<:AbstractEmitter}
    return variation_algorithm(archive, emitter; batch_size, variation)
end

"""
    CMAME(prob; dims, sigma0, n_emitters=5, batch_size=<CMA-ES default>,
          ranker=TwoStageImprovementRanker(), selection=FilterSelection(),
          restart=NoImprovementRestart(), x0=nothing, lower=-Inf, upper=Inf,
          bounds=nothing, genotype=default_genotype(prob), fitness=Float64,
          outside=ClampOutside(), phenotype=Nothing, device=nothing) -> QDAlgorithm

CMA-ME (Fontaine et al., 2020): a [`GridArchive`](@ref) with `dims` cells along each
descriptor dimension, similar to [`MAPElites`](@ref), and `n_emitters` independent
[`CMAEmitter`](@ref)s, each with its own search distribution. Each emitter is the
improvement emitter of the paper, which ranks candidates in two stages: first those that
found a new cell, by fitness; then those that improved an occupied cell, by how much
they gained over its elite; last those the archive rejected. Only the accepted
candidates are recombined into the next mean, and an emitter restarts from a random
elite when the archive rejects its whole batch. The paper runs 15 emitters of 37
candidates; the default is 5 emitters with the batch size of CMA-ES,
`4 + floor(3 log(dim))`, so pass `n_emitters=15, batch_size=37` for its settings.

`sigma0` is the initial step size of the search distributions and has no default,
because it depends on the scale of the solutions. The solutions must be real vectors;
their length is that of `random_solution(rng, prob)`. `lower` and `upper` bound the
solutions, and `x0` gives the mean of the first distribution of every emitter, by
default a random elite. The other arguments are those of [`MAPElites`](@ref) and
[`CMAEmitter`](@ref).

With `device`, an array type such as `CuArray`, the archive is a [`DeviceGridArchive`](@ref)
and the emitters are the searches of one [`DeviceCMAEmitter`](@ref): all searches ask
together, and their candidates are evaluated and added on the device as one batch, so
each search sees the archive as it was before the round. That pays off with many
emitters, hundreds rather than five.

# Example

```julia
prob = QualityDiversity.Benchmarks.Rastrigin(10)
result = solve(prob, CMAME(prob; dims=(20, 20), sigma0=1.0); budget=50_000, rng=Xoshiro(1))
qd_score(result.archive; offset=QualityDiversity.fitness_offset(prob))
```
"""
function CMAME(prob::AbstractQDProblem; dims::Tuple, sigma0::Real,
               bounds::Union{Tuple,Nothing}=nothing,
               genotype::Type=default_genotype(prob),
               fitness::Type{<:Real}=Float64,
               outside::OutsidePolicy=ClampOutside(), phenotype::Type=Nothing,
               device::Union{Type,Nothing}=nothing, kwargs...)
    archive = grid_archive(prob; dims, bounds, genotype, fitness, outside, phenotype, device)
    return CMAME(archive; sigma0, dim=solution_dim(prob), kwargs...)
end

"""
    CMAME(archive::AbstractArchive; sigma0, dim, n_emitters=5, kwargs...) -> QDAlgorithm

CMA-ME over any archive, such as a [`CVTArchive`](@ref): `archive` with `n_emitters`
[`CMAEmitter`](@ref)s for solutions of length `dim`. The keyword arguments are those of
[`CMAEmitter`](@ref). For a [`DeviceCellArchive`](@ref) the emitters are the `n_emitters`
searches of one [`DeviceCMAEmitter`](@ref).
"""
function CMAME(archive::AbstractArchive; sigma0::Real, dim::Integer, n_emitters::Integer=5, kwargs...)
    return QDAlgorithm(archive, emitter_tuple(() -> CMAEmitter(dim; sigma0, kwargs...), n_emitters))
end

function CMAME(archive::DeviceCellArchive; sigma0::Real, dim::Integer, n_emitters::Integer=5, kwargs...)
    return QDAlgorithm(archive, (DeviceCMAEmitter(dim; n_emitters, sigma0, kwargs...),))
end

"""
    CMAMAE(prob; dims, sigma0, threshold_min, learning_rate=0.01, n_emitters=5,
           batch_size=<CMA-ES default>, ranker=ImprovementRanker(),
           selection=MuSelection(), restart=ConvergenceRestart(), x0=nothing,
           lower=-Inf, upper=Inf, bounds=nothing, genotype=default_genotype(prob),
           fitness=Float64, outside=ClampOutside(), phenotype=Nothing) -> QDAlgorithm

CMA-MAE (Fontaine and Nikolaidis, 2023): the grid and the [`CMAEmitter`](@ref)s of
[`CMAME`](@ref), with a [`ThresholdArchive`](@ref) around the grid. Each cell keeps an
acceptance threshold ``t_e`` that rises slowly toward the fitness of its elites, so a
cell keeps rewarding improvement until its threshold catches up. A candidate with
``f(\\theta) > t_e`` replaces the elite of its cell, even if it is worse, and moves the
threshold by

```math
t_e \\leftarrow (1 - \\alpha)\\, t_e + \\alpha\\, f(\\theta),
```

the rule for one solution; a batch moves it by the batch rule of the paper (see
[`ThresholdArchive`](@ref)). Here ``\\alpha`` is `learning_rate`, and every ``t_e``
starts at `threshold_min`, which has no default: pass the lowest fitness the problem
can produce. ``\\alpha`` blends between optimization and exploration: with
``\\alpha = 0`` the thresholds never move and the emitters optimize the fitness as
CMA-ES does, and with ``\\alpha = 1`` the threshold is the fitness of the elite, as in
CMA-ME (under the paper's assumptions on restarts and selection).

The emitter rules differ from those of [`CMAME`](@ref): candidates are ranked by their
improvement ``f(\\theta) - t_e`` alone ([`ImprovementRanker`](@ref)), the best half is
recombined ([`MuSelection`](@ref)), and an emitter restarts only when its search
converges ([`ConvergenceRestart`](@ref)). The paper runs 15 emitters of 36
candidates with ``\\alpha = 0.01``; see [`CMAME`](@ref) for the default. The other
arguments are those of [`CMAME`](@ref), without `device`: the threshold archive runs
on the host.

# The returned archive

`solve` does not return the threshold archive, whose elites can get worse, but a plain
MAP-Elites archive with the best solution found in every cell. Every solution of the run
is offered to both: the emitters use the threshold archive, and the metrics of the run
describe the plain one. See [`result_archive`](@ref QualityDiversity.result_archive).

# Example

```julia
prob = QualityDiversity.Benchmarks.Rastrigin(10)
offset = QualityDiversity.fitness_offset(prob)
alg = CMAMAE(prob; dims=(20, 20), sigma0=1.0, threshold_min=-offset)
result = solve(prob, alg; budget=50_000, rng=Xoshiro(1))
qd_score(result.archive; offset)
```
"""
function CMAMAE(prob::AbstractQDProblem; dims::Tuple, sigma0::Real, threshold_min::Real,
                learning_rate::Real=0.01, n_emitters::Integer=5,
                ranker::AbstractRanker=ImprovementRanker(),
                selection::SelectionRule=MuSelection(),
                restart::RestartRule=ConvergenceRestart(),
                bounds::Union{Tuple,Nothing}=nothing,
                genotype::Type=default_genotype(prob),
                fitness::Type{<:Real}=Float64,
                outside::OutsidePolicy=ClampOutside(), phenotype::Type=Nothing, kwargs...)
    check_float_fitness(fitness, "ThresholdArchive")
    grid = grid_archive(prob; dims, bounds, genotype, fitness, outside, phenotype)
    archive = ThresholdArchive(grid; learning_rate, threshold_min)
    return CMAME(archive; sigma0, dim=solution_dim(prob), n_emitters, ranker, selection, restart, kwargs...)
end

"""
    DDS(prob; dims, sigma0, bandwidth, buffer_capacity=10_000, rng=Random.default_rng(),
        n_emitters=15, batch_size=36, ranker=ImprovementRanker(), selection=MuSelection(),
        restart=ConvergenceRestart(), x0=nothing, lower=-Inf, upper=Inf, bounds=nothing,
        genotype=default_genotype(prob), fitness=Float64, outside=ClampOutside(),
        phenotype=Nothing) -> QDAlgorithm

Density Descent Search with a kernel density estimate (DDS-KDE; Lee et al., 2024) moves
toward the regions of descriptor space the run has seldom visited. It places a Gaussian
bump of width `bandwidth` on each descriptor of a buffer of those found so far; their
sum, the density, is high where the run has often been. Each CMA-ES search ranks its
candidates by density, lowest first, and so follows the density downhill; as it fills a
region, the density there rises and it moves on. `bandwidth` is in descriptor units; the
paper finds about 5% of the width of descriptor space good.

The buffer holds at most `buffer_capacity` descriptors. Once it is full, the `n`-th
descriptor found replaces a random entry with probability `buffer_capacity / n`, so every
descriptor found so far is equally likely to be in it and regions explored early still
count as visited (reservoir sampling; see [`DensityArchive`](@ref)).

`DDS` builds a [`DensityArchive`](@ref) around a [`GridArchive`](@ref) with `dims` cells,
and `n_emitters` [`CMAEmitter`](@ref)s that rank their candidates by density, recombine the
best half and restart on convergence, the settings of the paper. It searches for diversity
alone: the fitness only decides which solution the grid keeps in a cell. `bandwidth`,
`buffer_capacity` and `rng`, which drives the buffer, are the arguments of the
[`DensityArchive`](@ref). For a reproducible run, seed `DDS` as well as `solve`, e.g.
`rng=Xoshiro(1)`: without it, `rng` is `Random.default_rng()`, which the seed of `solve`
does not set. The other arguments are those of [`CMAME`](@ref), without `device`: the
density archive runs on the host.

Density descent drives the searches toward empty regions, also out of the region where
the problem's descriptors change. On a problem that clips its solutions to a box, such as
`Rastrigin`, a search that leaves the box keeps drifting outside it: with the default
`strategy` it seldom converges, so it seldom restarts. Pass the box as `lower` and `upper`
to keep the searches inside. With `strategy=QualityDiversity.PyribsCMAES` such a search
restarts sooner, as in pyribs by looking at the eigenvalues of the covariance matrix.

# Example

```julia
prob = QualityDiversity.Benchmarks.Rastrigin(10)
alg = DDS(prob; dims=(20, 20), sigma0=0.5, bandwidth=0.5, rng=Xoshiro(1))
result = solve(prob, alg; budget=50_000, rng=Xoshiro(2))
coverage(result.archive)
```
"""
function DDS(prob::AbstractQDProblem; dims::Tuple, sigma0::Real, bandwidth::Real,
             buffer_capacity::Integer=10_000, rng::AbstractRNG=Random.default_rng(),
             n_emitters::Integer=15, batch_size::Integer=36,
             ranker::AbstractRanker=ImprovementRanker(),
             selection::SelectionRule=MuSelection(),
             restart::RestartRule=ConvergenceRestart(),
             bounds::Union{Tuple,Nothing}=nothing,
             genotype::Type=default_genotype(prob),
             fitness::Type{<:Real}=Float64,
             outside::OutsidePolicy=ClampOutside(), phenotype::Type=Nothing, kwargs...)
    check_float_fitness(fitness, "DensityArchive")
    grid = grid_archive(prob; dims, bounds, genotype, fitness, outside, phenotype)
    archive = DensityArchive(grid; bandwidth, buffer_capacity, rng)
    return CMAME(archive; sigma0, dim=solution_dim(prob), n_emitters, batch_size, ranker, selection,
                 restart, kwargs...)
end

"""
    CMAMEGA(prob; dims, sigma0, optimizer=AdamAscent(), n_emitters=1,
            batch_size=<CMA-ES default>, ranker=TwoStageImprovementRanker(),
            selection=FilterSelection(), restart=NoImprovementRestart(), x0=nothing,
            normalize=true, bounds=nothing, genotype=default_genotype(prob), fitness=Float64,
            outside=ClampOutside(), phenotype=Nothing) -> QDAlgorithm

CMA-MEGA (Fontaine and Nikolaidis, 2021, "Differentiable Quality Diversity"), for problems
whose fitness `f` and descriptor `m` are differentiable. Each emitter keeps one point `θ`.
A child is `θ` plus a weighted sum of its gradients, `c₀∇f + Σⱼ cⱼ∇mⱼ`, where `mⱼ` is
component `j` of the descriptor, as in [`OMGMEGA`](@ref). Here the weights `c` come from
CMA-ES, which learns which weights improve the archive, and `θ` moves along the best of
them.

The algorithm is a [`GridArchive`](@ref) with `dims` cells along each descriptor
dimension, as for [`MAPElites`](@ref), and `n_emitters`
[`GradientArborescenceEmitter`](@ref)s. The problem must provide the gradients; see
[`evaluate_gradient`](@ref QualityDiversity.evaluate_gradient). The ranking, selection
and restart rules and the optimizer are those of CMA-MEGA (Adam) in the paper, which runs
one emitter of 36 candidates. The default batch size is that of CMA-ES over the `N + 1`
gradient coefficients, `4 + floor(3 log(N + 1))` for `N` descriptor dimensions, as in
pyribs; pass `batch_size=36` for the setting of the paper.

`sigma0` is the initial step size of the distribution of the gradient coefficients and has
no default; the paper uses `10` on the sphere and Rastrigin benchmarks. The other arguments
are those of [`MAPElites`](@ref) and [`GradientArborescenceEmitter`](@ref).

# Example

```julia
prob = QualityDiversity.Benchmarks.Sphere(100)    # gradients in closed form
result = solve(prob, CMAMEGA(prob; dims=(100, 100), sigma0=10.0); budget=20_000, rng=Xoshiro(1))
coverage(result.archive)
```
"""
function CMAMEGA(prob::AbstractQDProblem; dims::Tuple, sigma0::Real,
                 bounds::Union{Tuple,Nothing}=nothing,
                 genotype::Type=default_genotype(prob),
                 fitness::Type{<:Real}=Float64,
                 outside::OutsidePolicy=ClampOutside(), phenotype::Type=Nothing, kwargs...)
    archive = grid_archive(prob; dims, bounds, genotype, fitness, outside, phenotype)
    return CMAMEGA(archive; sigma0, dim=solution_dim(prob), kwargs...)
end

"""
    CMAMEGA(archive::AbstractArchive; sigma0, dim, n_emitters=1, kwargs...) -> QDAlgorithm

CMA-MEGA over any archive with `SVector` descriptors, such as a [`CVTArchive`](@ref):
`archive` with `n_emitters` [`GradientArborescenceEmitter`](@ref)s for solutions of length
`dim`. The keyword arguments are those of [`GradientArborescenceEmitter`](@ref).
"""
function CMAMEGA(archive::AbstractArchive{G,F,SVector{N,Float64}}; sigma0::Real, dim::Integer,
                 n_emitters::Integer=1, kwargs...) where {G,F,N}
    make() = GradientArborescenceEmitter(dim; n_descriptors=N, sigma0, kwargs...)
    return QDAlgorithm(archive, emitter_tuple(make, n_emitters))
end

function CMAMEGA(archive::AbstractArchive; kwargs...)
    throw(ArgumentError("differentiable quality diversity needs an archive with SVector descriptors, not a $(nameof(typeof(archive)))"))
end

"""
    CMAMAEGA(prob; dims, sigma0, threshold_min, learning_rate=0.01, optimizer=AdamAscent(),
             n_emitters=1, batch_size=<CMA-ES default>, ranker=ImprovementRanker(),
             selection=MuSelection(), restart=ConvergenceRestart(), x0=nothing,
             normalize=true, bounds=nothing, genotype=default_genotype(prob), fitness=Float64,
             outside=ClampOutside(), phenotype=Nothing) -> QDAlgorithm

CMA-MAEGA (Fontaine and Nikolaidis, 2023, "Covariance Matrix Adaptation MAP-Annealing"):
[`CMAMEGA`](@ref) with the archive of [`CMAMAE`](@ref), for problems whose fitness and
descriptor are differentiable: children step from a point along the gradients of both, with
weights that CMA-ES learns. A candidate is ranked by how far its fitness exceeds the
threshold of its cell, and a threshold moves toward the fitness of the solutions that pass
it only slowly, at the rate `learning_rate`. A search therefore keeps improving a region
until its thresholds catch up, instead of leaving a cell as soon as it is filled. A higher
rate favors exploration; `learning_rate=1` makes a threshold the fitness of the elite, as in
CMA-MEGA. The paper uses `0.01`.

The algorithm is a [`ThresholdArchive`](@ref) around a [`GridArchive`](@ref) with the rules
of [`CMAMAE`](@ref): the best half of the candidates recombined, restarts on convergence
only. The problem must provide the gradients; see
[`evaluate_gradient`](@ref QualityDiversity.evaluate_gradient). `threshold_min` and
`learning_rate` are those of the [`ThresholdArchive`](@ref); `optimizer`, the rule that
moves the solution point, is that of the [`GradientArborescenceEmitter`](@ref)s. The default
batch size is that of [`CMAMEGA`](@ref). As for [`CMAMAE`](@ref), `solve` returns a plain
MAP-Elites archive with the best solution found in every cell, not the threshold archive.
"""
function CMAMAEGA(prob::AbstractQDProblem; dims::Tuple, sigma0::Real, threshold_min::Real,
                  learning_rate::Real=0.01,
                  ranker::AbstractRanker=ImprovementRanker(),
                  selection::SelectionRule=MuSelection(),
                  restart::RestartRule=ConvergenceRestart(),
                  bounds::Union{Tuple,Nothing}=nothing,
                  genotype::Type=default_genotype(prob),
                  fitness::Type{<:Real}=Float64,
                  outside::OutsidePolicy=ClampOutside(), phenotype::Type=Nothing, kwargs...)
    check_float_fitness(fitness, "ThresholdArchive")
    grid = grid_archive(prob; dims, bounds, genotype, fitness, outside, phenotype)
    archive = ThresholdArchive(grid; learning_rate, threshold_min)
    return CMAMEGA(archive; sigma0, dim=solution_dim(prob), ranker, selection, restart, kwargs...)
end

"""
    OMGMEGA(prob; dims, sigma0, batch_size=64, normalize=true, bounds=nothing,
            genotype=default_genotype(prob), fitness=Float64, outside=ClampOutside(),
            phenotype=Nothing) -> QDAlgorithm

OMG-MEGA (Fontaine and Nikolaidis, 2021, "Differentiable Quality Diversity"), for problems
whose fitness `f` and descriptor `m` are differentiable: MAP-Elites with a gradient step in
place of a random mutation. A child is a random elite plus a weighted sum of its
gradients, `c₀∇f + Σⱼ cⱼ∇mⱼ`, where `mⱼ` is component `j` of the descriptor. The weights
`c` are random, with standard deviation `sigma0`. `c₀` is never negative, so the step does
not lower the fitness to first order, while the other weights move the child in a random
direction in descriptor space.

`OMGMEGA` builds a [`GradientArchive`](@ref) around a [`GridArchive`](@ref) with `dims`
cells along each descriptor dimension, and a [`GradientOperatorEmitter`](@ref). Every
solution of the run is evaluated with its gradients; see [`evaluate_gradient`](@ref
QualityDiversity.evaluate_gradient). `sigma0` has no default; the paper uses `10` on the
sphere and Rastrigin benchmarks. The paper draws 36 children per round; the default
`batch_size=64` is that of [`MAPElites`](@ref). The other arguments are those of
[`MAPElites`](@ref) and [`GradientOperatorEmitter`](@ref).
"""
function OMGMEGA(prob::AbstractQDProblem; dims::Tuple, sigma0::Real,
                 bounds::Union{Tuple,Nothing}=nothing,
                 genotype::Type=default_genotype(prob),
                 fitness::Type{<:Real}=Float64,
                 outside::OutsidePolicy=ClampOutside(), phenotype::Type=Nothing, kwargs...)
    archive = GradientArchive(grid_archive(prob; dims, bounds, genotype, fitness, outside, phenotype))
    return OMGMEGA(archive; sigma0, kwargs...)
end

"""
    OMGMEGA(archive::GradientArchive; sigma0, batch_size=64, normalize=true) -> QDAlgorithm

OMG-MEGA over any [`GradientArchive`](@ref), such as one around a [`CVTArchive`](@ref).
"""
OMGMEGA(archive::GradientArchive; sigma0::Real, batch_size::Integer=64, normalize::Bool=true) =
    QDAlgorithm(archive, (GradientOperatorEmitter(; sigma0, batch_size, normalize),))

# Length of the solutions of `prob`, from one random solution, drawn as `default_genotype`
# draws it.
solution_dim(prob::AbstractQDProblem) = length(random_solution(Random.Xoshiro(0), prob))

# The reference point of the problem, as a default for the keyword of the same name.
problem_reference_point(prob) = reference_point(prob)

"""
    MOME(prob; dims, reference_point=reference_point(prob), max_front=50, batch_size=64,
         variation=GaussianMutation(0.1), emitter=VariationEmitter, bounds=nothing,
         genotype=default_genotype(prob), outside=ClampOutside(), duplicates=RejectDuplicates(),
         full_front=RejectNewcomer(), phenotype=Nothing) -> QDAlgorithm

Multi-objective MAP-Elites (Pierrot et al., 2022), for problems whose fitness is a vector of
objectives, all maximized. Instead of one elite, each cell keeps a Pareto front of at most
`max_front` solutions, in a [`ParetoGridArchive`](@ref) with `dims` cells along each
descriptor dimension. One [`VariationEmitter`](@ref) makes `batch_size` children per round
with `variation`; a parent is drawn uniformly from the front of a cell drawn uniformly among
the occupied ones. `emitter=ParallelVariationEmitter` makes the children in parallel, as for
[`MAPElites`](@ref).

The default `variation` is `GaussianMutation(0.1)`, as for [`MAPElites`](@ref); the paper
uses polynomial mutation with `eta=1` and a crossover, of which
`variation=PolynomialMutation(lower, upper; eta=1)` is the mutation. `reference_point` is
the corner from which hypervolume is measured; a problem can supply it with
[`reference_point`](@ref QualityDiversity.reference_point). `duplicates` and `full_front`
decide what happens to a solution whose objectives equal those of a stored one, and to one
that reaches a full front; see [`ParetoGridArchive`](@ref).

`solve` returns the archive, and a run records its MOQD score, coverage, the largest
hypervolume of a cell and the number of solutions.

# Example

```julia
prob = QualityDiversity.Benchmarks.BiSphere(10)
result = solve(prob, MOME(prob; dims=(20, 20)); budget=50_000, rng=Xoshiro(1))
qd_score(result.archive), global_hypervolume(result.archive)
```
"""
function MOME(prob::AbstractQDProblem; dims::Tuple,
              reference_point::AbstractVector{<:Real}=problem_reference_point(prob),
              max_front::Integer=50, batch_size::Integer=64,
              variation::AbstractVariation=GaussianMutation(0.1),
              emitter::Type{E}=VariationEmitter,
              bounds::Union{Tuple,Nothing}=nothing, genotype::Type=default_genotype(prob),
              outside::OutsidePolicy=ClampOutside(), duplicates::DuplicatePolicy=RejectDuplicates(),
              full_front::FullFrontPolicy=RejectNewcomer(),
              phenotype::Type=Nothing) where {E<:AbstractEmitter}
    archive = ParetoGridArchive(prob; dims, reference_point, max_front, bounds, genotype, outside,
                                duplicates, full_front, phenotype)
    return variation_algorithm(archive, emitter; batch_size, variation)
end

"""
    MOME(archive::ParetoGridArchive; batch_size=64, variation=GaussianMutation(0.1),
         emitter=VariationEmitter) -> QDAlgorithm

MOME over a given archive: `archive` with one [`VariationEmitter`](@ref), or an emitter of
the type `emitter`.
"""
function MOME(archive::AbstractParetoArchive; batch_size::Integer=64,
              variation::AbstractVariation=GaussianMutation(0.1),
              emitter::Type{E}=VariationEmitter) where {E<:AbstractEmitter}
    return variation_algorithm(archive, emitter; batch_size, variation)
end

"""
    MELS(prob::SampledSpread; dims, batch_size=64, variation=GaussianMutation(0.1),
         emitter=VariationEmitter, bounds=nothing, genotype=default_genotype(prob),
         fitness=Float64, outside=ClampOutside(), phenotype=Nothing) -> QDAlgorithm

MAP-Elites with low spread (Mace et al., 2023): MAP-Elites for a noisy problem in which an
elite is replaced only by a solution with higher fitness and no larger spread, the mean
distance between the descriptors of its evaluations. The archive is a
[`SpreadArchive`](@ref) around a [`GridArchive`](@ref) with `dims` cells along each
descriptor dimension, and one [`VariationEmitter`](@ref) applies `variation` to
`batch_size` children per round.

`prob` is a [`SampledSpread`](@ref) problem, which evaluates every solution `n_samples`
times; pass the same problem to `solve`. The other arguments are those of
[`MAPElites`](@ref); `emitter=ParallelVariationEmitter` makes the children in parallel.

# Example

```julia
noisy = StochasticQDProblem((rng, x) -> (-sum(abs2, x), (x[1], x[2]) .+ 0.05 .* randn(rng, 2));
                            init=rng -> randn(rng, 5), bounds=((-3, 3), (-3, 3)))
prob = SampledSpread(noisy; n_samples=10)
result = solve(prob, MELS(prob; dims=(20, 20)); budget=200_000, rng=Xoshiro(1))
```
"""
function MELS(prob::SampledSpread; dims::Tuple, batch_size::Integer=64,
              variation::AbstractVariation=GaussianMutation(0.1),
              emitter::Type{E}=VariationEmitter,
              bounds::Union{Tuple,Nothing}=nothing, genotype::Type=default_genotype(prob),
              fitness::Type{<:Real}=Float64, outside::OutsidePolicy=ClampOutside(),
              phenotype::Type=Nothing) where {E<:AbstractEmitter}
    archive = SpreadArchive(grid_archive(prob; dims, bounds, genotype, fitness, outside, phenotype))
    return variation_algorithm(archive, emitter; batch_size, variation)
end

function MELS(prob::AbstractQDProblem; kwargs...)
    throw(ArgumentError("MELS needs a SampledSpread problem, which evaluates every solution several times: wrap the stochastic problem as SampledSpread(prob; n_samples)"))
end

"""
    MELS(archive::SpreadArchive; batch_size=64, variation=GaussianMutation(0.1),
         emitter=VariationEmitter) -> QDAlgorithm

MELS over a given archive, such as a [`SpreadArchive`](@ref) around a [`CVTArchive`](@ref):
`archive` with one [`VariationEmitter`](@ref), or an emitter of the type `emitter`.
"""
function MELS(archive::SpreadArchive; batch_size::Integer=64,
              variation::AbstractVariation=GaussianMutation(0.1),
              emitter::Type{E}=VariationEmitter) where {E<:AbstractEmitter}
    return variation_algorithm(archive, emitter; batch_size, variation)
end
