"""
    StochasticQDProblem(f; init, bounds)
    StochasticQDProblem(f; init, categories)

Wrap a function of a random number generator and a solution as a stochastic problem.
`f(rng, x)` returns a `(fitness, descriptor)` or `(fitness, descriptor, phenotype)` tuple
for the solution `x` and draws every random number from `rng`. The other arguments are those
of [`QDProblem`](@ref). See
[`AbstractStochasticQDProblem`](@ref) for how the generators are made, and note that
`f` is called from several threads at once.

# Example

```jldoctest
julia> using QualityDiversity, Random

julia> prob = StochasticQDProblem((rng, x) -> (-sum(abs2, x) + 0.1 * randn(rng), (x[1], x[2]));
                                  init = rng -> randn(rng, 2), bounds = ((-3, 3), (-3, 3)));

julia> a = QualityDiversity.evaluate(Xoshiro(1), prob, [1.0, 2.0]);

julia> a == QualityDiversity.evaluate(Xoshiro(1), prob, [1.0, 2.0])
true

julia> a.fitness == QualityDiversity.evaluate(Xoshiro(2), prob, [1.0, 2.0]).fitness
false
```
"""
struct StochasticQDProblem{F,I,S} <: AbstractStochasticQDProblem
    f::F
    init::I
    space::S
end

StochasticQDProblem(f; init, bounds=nothing, categories=nothing) =
    StochasticQDProblem(f, init, problem_space(bounds, categories))

evaluate(rng::AbstractRNG, prob::StochasticQDProblem, x) = evaluation_of(prob.space, prob.f(rng, x))

random_solution(rng::AbstractRNG, prob::StochasticQDProblem) = prob.init(rng)

descriptor_bounds(prob::StochasticQDProblem{F,I,<:Tuple}) where {F,I} = prob.space

descriptor_categories(prob::StochasticQDProblem{F,I,<:DescriptorCategories}) where {F,I} =
    prob.space.values

# A problem that scores a solution by `n_samples` evaluations of the stochastic problem in its
# field `problem`: `Sampled` and `SampledSpread`. What it does not define itself comes from
# the wrapped problem.
abstract type AbstractSampledProblem <: AbstractStochasticQDProblem end

random_solution(rng::AbstractRNG, prob::AbstractSampledProblem) = random_solution(rng, prob.problem)

default_genotype(prob::AbstractSampledProblem) = default_genotype(prob.problem)

descriptor_bounds(prob::AbstractSampledProblem) = descriptor_bounds(prob.problem)

fitness_offset(prob::AbstractSampledProblem) = fitness_offset(prob.problem)

evaluations_per_solution(prob::AbstractSampledProblem) =
    prob.n_samples * evaluations_per_solution(prob.problem)

# Throws unless the wrapper called `name` can take `problem` and `n_samples`.
function check_sampling(name, problem, n_samples)
    n_samples >= 1 || throw(ArgumentError("n_samples must be at least 1, got $n_samples"))
    if descriptor_categories(problem) !== nothing
        throw(ArgumentError("$name needs a problem with descriptor_bounds, but $(nameof(typeof(problem))) has descriptor_categories: categories cannot be averaged and have no distance"))
    end
    return nothing
end

# The default `aggregate` of `Sampled` and `SampledSpread`.
mean(values) = sum(values) / length(values)

"""
    Sampled(prob; n_samples, aggregate=mean)

Score every solution of the stochastic problem `prob` with `n_samples` evaluations and
return the mean of their fitness and, for every dimension, of their descriptor. An archive
then holds the averages and not the single lucky evaluation that a noisy problem can give a
poor solution.

`aggregate` is the function that turns the values of the evaluations, a vector of
floating-point numbers, into one number. Any function works: `aggregate=median`, with
`median` from the standard library Statistics, is less sensitive to outliers than the mean,
and `aggregate=minimum` scores a solution by its worst evaluation. The same function is
applied to every descriptor dimension, so a function meant for the fitness, such as
`minimum` or the mean minus a standard deviation, also shifts the descriptor and can move
the solution to another cell. It must not change the vector, and it is called from several
threads at once.

`Sampled` is itself a stochastic problem; the evaluations of one solution run one after the
other with the generator of that solution, so the results are reproducible from the seed of
the run. Every evaluation counts against the budget of a run, so `n_samples` times fewer
solutions are scored for the same budget; see
[`evaluations_per_solution`](@ref QualityDiversity.evaluations_per_solution). The fitness
must be a real number and the descriptor a vector of real numbers, so a problem with
`descriptor_categories` is refused. The descriptor bounds, the fitness offset and the default
genotype type are those of `prob`.

If `prob` returns a phenotype, the result has the phenotype that occurs most often among
the evaluations, compared with `isequal`; on a tie, the one that occurs first. The
`aggregate` function applies to the fitness and the descriptor only. A phenotype type without its
own `isequal` and `hash` compares by identity, so every evaluation differs and the result has
the phenotype of the first. A problem may return `nothing` for some evaluations, such as a
simulation that failed; `nothing` then counts as a phenotype, and the archive needs a type that
allows it, such as `phenotype=Union{Nothing,String}`.

# Example

```jldoctest
julia> using QualityDiversity, Random

julia> noisy = StochasticQDProblem((rng, x) -> (-x[1]^2 + randn(rng), (x[1], x[2]));
                                   init = rng -> randn(rng, 2), bounds = ((-3, 3), (-3, 3)));

julia> prob = Sampled(noisy; n_samples=100);

julia> ev = QualityDiversity.evaluate(Xoshiro(1), prob, [1.0, 0.5]);

julia> abs(ev.fitness + 1) < 0.5
true

julia> QualityDiversity.evaluations_per_solution(prob)
100
```
"""
struct Sampled{P<:AbstractStochasticQDProblem,A} <: AbstractSampledProblem
    problem::P
    n_samples::Int
    aggregate::A

    function Sampled{P,A}(problem::P, n_samples::Integer, aggregate::A) where {P,A}
        check_sampling(:Sampled, problem, n_samples)
        return new{P,A}(problem, n_samples, aggregate)
    end
end

function Sampled(problem::AbstractStochasticQDProblem; n_samples::Integer, aggregate=mean)
    return Sampled{typeof(problem),typeof(aggregate)}(problem, n_samples, aggregate)
end

function Sampled(problem::AbstractQDProblem; kwargs...)
    throw(ArgumentError("Sampled needs a stochastic problem, but $(nameof(typeof(problem))) is deterministic: its evaluations would all be the same"))
end

function evaluate(rng::AbstractRNG, prob::Sampled, x)
    evs = sample_evaluations(rng, prob, x)
    fitness = prob.aggregate([float(ev.fitness) for ev in evs])
    descriptor = aggregate_descriptor(prob.aggregate, [float(ev.descriptor) for ev in evs])
    phenotype = most_frequent([ev.phenotype for ev in evs])
    return Evaluation(fitness, descriptor, phenotype)
end

# The `prob.n_samples` evaluations of `x` by the wrapped problem, one after the other with
# `rng`. Their phenotypes may have different types, such as `nothing` for some of them.
function sample_evaluations(rng::AbstractRNG, prob::AbstractSampledProblem, x)
    evs = [evaluate(rng, prob.problem, x) for _ in 1:prob.n_samples]
    name = nameof(typeof(prob))
    for ev in evs
        ev.fitness isa Real ||
            throw(ArgumentError("$name needs a real fitness, got a $(typeof(ev.fitness))"))
        ev.descriptor isa SVector{<:Any,<:Real} ||
            throw(ArgumentError("$name needs a descriptor that is an SVector of real numbers, got a $(typeof(ev.descriptor))"))
    end
    return evs
end

# The value that occurs most often in `values`, compared with `isequal`; the first one on
# a tie.
most_frequent(::AbstractVector{Nothing}) = nothing
function most_frequent(values::AbstractVector{T}) where {T}
    counts = Dict{T,Int}()
    for v in values
        counts[v] = get(counts, v, 0) + 1
    end
    return argmax(v -> counts[v], values)
end

# `aggregate` applied to every dimension of the descriptors.
function aggregate_descriptor(aggregate, descriptors::Vector{<:SVector{N}}) where {N}
    return SVector(ntuple(i -> aggregate([d[i] for d in descriptors]), Val(N)))
end

"""
    DescriptorSamples{N}(samples::Vector{SVector{N,Float64}})

The descriptors of the evaluations of one solution, in the order of the evaluations: the
descriptor of an [`Evaluation`](@ref) of a [`SampledSpread`](@ref) problem. It is an
`AbstractVector` whose entries are the descriptors. A [`SpreadArchive`](@ref) finds the cell
and the spread of the solution from them.
"""
struct DescriptorSamples{N} <: AbstractVector{SVector{N,Float64}}
    samples::Vector{SVector{N,Float64}}
end

Base.size(d::DescriptorSamples) = size(d.samples)
Base.getindex(d::DescriptorSamples, i::Int) = d.samples[i]
Base.IndexStyle(::Type{<:DescriptorSamples}) = IndexLinear()

"""
    SampledSpread(prob; n_samples, aggregate=mean)

Score every solution of the stochastic problem `prob` with `n_samples` evaluations, as
[`Sampled`](@ref) does, but keep every descriptor: the evaluation has the mean fitness (or
what another `aggregate` function makes of the fitness values), the descriptors of all the
evaluations as a [`DescriptorSamples`](@ref), and the phenotype that occurs most often. A
[`SpreadArchive`](@ref), the archive of [`MELS`](@ref), takes these evaluations, and only
it: the cell of a solution and its spread depend on the cells of the archive.

The evaluations of one solution run one after the other with the generator of that
solution, and each counts against the budget of a run. The fitness must be a real number
and the descriptor a vector of real numbers, so a problem with `descriptor_categories` is
refused. The descriptor bounds, the fitness offset and the default genotype type are those of
`prob`.

# Example

```jldoctest
julia> using QualityDiversity, Random

julia> noisy = StochasticQDProblem((rng, x) -> (-x[1]^2 + randn(rng), (x[1], x[2] + 0.1 * randn(rng)));
                                   init = rng -> randn(rng, 2), bounds = ((-3, 3), (-3, 3)));

julia> ev = QualityDiversity.evaluate(Xoshiro(1), SampledSpread(noisy; n_samples=5), [1.0, 0.5]);

julia> length(ev.descriptor), ev.descriptor[1][1]
(5, 1.0)
```
"""
struct SampledSpread{P<:AbstractStochasticQDProblem,A} <: AbstractSampledProblem
    problem::P
    n_samples::Int
    aggregate::A

    function SampledSpread{P,A}(problem::P, n_samples::Integer, aggregate::A) where {P,A}
        check_sampling(:SampledSpread, problem, n_samples)
        return new{P,A}(problem, n_samples, aggregate)
    end
end

function SampledSpread(problem::AbstractStochasticQDProblem; n_samples::Integer, aggregate=mean)
    return SampledSpread{typeof(problem),typeof(aggregate)}(problem, n_samples, aggregate)
end

function SampledSpread(problem::AbstractQDProblem; kwargs...)
    throw(ArgumentError("SampledSpread needs a stochastic problem, but $(nameof(typeof(problem))) is deterministic: its evaluations would all be the same and its spread zero"))
end

function evaluate(rng::AbstractRNG, prob::SampledSpread, x)
    evs = sample_evaluations(rng, prob, x)
    fitness = prob.aggregate([float(ev.fitness) for ev in evs])
    descriptors = descriptor_samples([ev.descriptor for ev in evs])
    phenotype = most_frequent([ev.phenotype for ev in evs])
    return Evaluation(fitness, descriptors, phenotype)
end

descriptor_samples(descriptors::Vector{SVector{N,Float64}}) where {N} = DescriptorSamples{N}(descriptors)
descriptor_samples(descriptors::Vector{<:SVector{N}}) where {N} =
    DescriptorSamples{N}(map(SVector{N,Float64}, descriptors))
