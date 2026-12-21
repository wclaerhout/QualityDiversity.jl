"""
    VariationEmitter(op; batch_size)

Emitter that draws parents uniformly from the archive and applies the variation
operator `op`, giving `batch_size` children. A mutation takes one parent per
child and a crossover two, as [`n_parents(op)`](@ref QualityDiversity.n_parents)
says; the parents are drawn with replacement. It keeps no state, so it is the
emitter of MAP-Elites.
"""
struct VariationEmitter{V<:AbstractVariation} <: AbstractEmitter
    op::V
    batch_size::Int
    function VariationEmitter(op::V, batch_size::Integer) where {V<:AbstractVariation}
        batch_size >= 1 ||
            throw(ArgumentError("batch_size must be at least 1, got $batch_size"))
        return new{V}(op, batch_size)
    end
end

VariationEmitter(op::AbstractVariation; batch_size::Integer) = VariationEmitter(op, batch_size)

batch_size(emitter::VariationEmitter) = emitter.batch_size

function ask(rng::AbstractRNG, emitter::VariationEmitter, archive::AbstractArchive{G}) where {G}
    children = Vector{G}(undef, emitter.batch_size)
    return vary_batch!(children, rng, emitter.op, archive, Val(n_parents(emitter.op)))
end

function vary_batch!(children, rng, op, archive, ::Val{1})
    parents = sample_elites(rng, archive, length(children))
    for i in eachindex(children, parents)
        children[i] = vary(rng, op, parents[i])
    end
    return children
end

function vary_batch!(children, rng, op, archive, ::Val{2})
    first_parents = sample_elites(rng, archive, length(children))
    second_parents = sample_elites(rng, archive, length(children))
    for i in eachindex(children, first_parents, second_parents)
        children[i] = vary(rng, op, first_parents[i], second_parents[i])
    end
    return children
end

"""
    ParallelVariationEmitter(op; batch_size)

Emitter that draws parents uniformly from the archive and applies the variation operator
`op`, as [`VariationEmitter`](@ref) does, but makes the children of a batch in parallel,
one task per child. It pays off when `vary` is slow, for example when it calls an
external tool or waits on a server: every child of the batch can then be in progress at
once, also with more children than threads. For a cheap `vary`, starting a task per child
costs more than it saves, and `VariationEmitter` is faster. [`MAPElites`](@ref),
[`MOME`](@ref) and [`MELS`](@ref) build it with `emitter=ParallelVariationEmitter`.

Before the parallel section, `ask` draws from the run's generator, in order, the parents
(as `VariationEmitter` does) and then one `UInt64` seed per child, and child `i` is made
with `Xoshiro(seed_i)`. A run is therefore reproducible from its seed whatever the number
of threads, provided `vary` gives the same child for the same parents and generator; an
operator whose result depends on shared or outside state, such as a cache, need not. For
the same seed its children differ from those of `VariationEmitter`.

`vary` is called from several tasks at once, so `op` must be safe to use concurrently. All
tasks share the one `op` that the emitter holds, and so do all runs of an algorithm. An error that `vary` throws in a
task is rethrown by `ask` as it is. Code that calls Python through PythonCall must not do
so from another thread without taking the Python lock (the GIL) first, and only one
thread runs Python at a time.

# Examples
```jldoctest
julia> using QualityDiversity, Random

julia> archive = GridArchive((4,), ((0, 1),));

julia> QualityDiversity.add!(archive, [0.0, 0.0], Evaluation(0.0, [0.5]));

julia> emitter = ParallelVariationEmitter(GaussianMutation(0.1); batch_size=8);

julia> length(QualityDiversity.ask(Xoshiro(1), emitter, archive))
8
```
"""
struct ParallelVariationEmitter{V<:AbstractVariation} <: AbstractEmitter
    op::V
    batch_size::Int
    function ParallelVariationEmitter(op::V, batch_size::Integer) where {V<:AbstractVariation}
        batch_size >= 1 ||
            throw(ArgumentError("batch_size must be at least 1, got $batch_size"))
        return new{V}(op, batch_size)
    end
end

ParallelVariationEmitter(op::AbstractVariation; batch_size::Integer) = ParallelVariationEmitter(op, batch_size)

batch_size(emitter::ParallelVariationEmitter) = emitter.batch_size

function ask(rng::AbstractRNG, emitter::ParallelVariationEmitter, archive::AbstractArchive{G}) where {G}
    children = Vector{G}(undef, emitter.batch_size)
    return parallel_vary_batch!(children, rng, emitter.op, archive, Val(n_parents(emitter.op)))
end

function parallel_vary_batch!(children, rng, op, archive, ::Val{1})
    parents = sample_elites(rng, archive, length(children))
    seeds = child_seeds(rng, children)
    each_child!(i -> vary(Random.Xoshiro(seeds[i]), op, parents[i]), children)
    return children
end

function parallel_vary_batch!(children, rng, op, archive, ::Val{2})
    first_parents = sample_elites(rng, archive, length(children))
    second_parents = sample_elites(rng, archive, length(children))
    seeds = child_seeds(rng, children)
    each_child!(i -> vary(Random.Xoshiro(seeds[i]), op, first_parents[i], second_parents[i]), children)
    return children
end

# One draw at a time: the seed of a child is the draw at its position, whatever the
# length of the batch.
child_seeds(rng, children) = [rand(rng, UInt64) for _ in eachindex(children)]

# Sets `children[i] = f(i)` for every index, each in its own task, so that a task that
# waits gives its thread to another.
function each_child!(f::F, children::Vector) where {F}
    try
        @sync for i in eachindex(children)
            Threads.@spawn children[i] = f(i)
        end
    catch err
        throw(task_error(err))
    end
    return children
end
