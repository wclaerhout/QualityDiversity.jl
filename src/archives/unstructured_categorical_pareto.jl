"""
    UnstructuredCategoricalParetoArchive{G,F}(; reference_point, capacity, max_front=50, descriptor=Any, …)
    UnstructuredCategoricalParetoArchive(prob::AbstractQDProblem; reference_point, capacity, …)

Archive that keeps a Pareto front in every cell, like a [`ParetoGridArchive`](@ref), but
whose cells are **created as they are found** instead of coming from a grid fixed in
advance. A cell is a descriptor value, which may be anything with `hash` and `isequal`: a
tuple, a `Symbol`, a `String`, an integer. Use it when the values a descriptor can take are
discrete and *not known before the search runs* — a scaffold, a set of building blocks, the
reactions that build a target — so no grid over them can be written down.

This is what a [`ParetoGridArchive`](@ref) cannot express. A grid needs its cells enumerated
up front, which is possible only when the descriptor's whole value set is known in advance;
where it is, the two archives behave identically, because a grid cell and a descriptor value
are then the same thing. Where it is not, a grid either cannot be built or must be padded
with cells nothing can ever reach, and [`coverage`](@ref) then measures the padding.

It is the Pareto counterpart of [`UnstructuredCategoricalArchive`](@ref). Like
[`UnstructuredArchive`](@ref) it has no fixed partition, but it decides whether two
solutions share a cell by `isequal` on the descriptor rather than by Euclidean distance
under a `novelty_threshold`, so there is no metric and no nearest neighbour.

`capacity` is the most cells to keep, a **memory bound and not a statement about the
descriptor space**: once it is reached, a solution with an unseen descriptor is `Rejected`
and one in an existing cell still competes for that cell's front. [`coverage`](@ref) is the
fraction of that bound in use, so it says how close the archive is to full and nothing about
how much of the space has been explored; report [`length`](@ref) and
[`n_solutions`](@ref) instead.

`descriptor` is the descriptor type, `Any` by default; give the concrete type — say
`Tuple{Int,Int}` — for a concretely typed archive. `G` is the genotype type, `reference_point`
fixes the number of objectives, and `max_front`, `outside`, `duplicates`, `full_front` and
`phenotype` mean exactly what they do for a [`ParetoGridArchive`](@ref). There is no
`outside` policy: every descriptor of the right type belongs to a cell.

[`cell_index`](@ref) returns the ordinal of the cell holding a descriptor **in the order the
cells were found**, or `0` for a descriptor not yet seen — so an index is stable once given
out, but an archive that has seen different solutions numbers its cells differently.
[`cell_key`](@ref) maps an ordinal back to its descriptor.

# Examples

```jldoctest
julia> using QualityDiversity

julia> archive = UnstructuredCategoricalParetoArchive{Vector{Float64}}(;
           reference_point=[0.0, 0.0], capacity=100, descriptor=Tuple{Symbol,Int});

julia> QualityDiversity.add!(archive, [1.0], Evaluation([2.0, 1.0], (:amide, 3)));

julia> QualityDiversity.add!(archive, [2.0], Evaluation([1.0, 2.0], (:amide, 3)));

julia> length(archive), QualityDiversity.n_solutions(archive)
(1, 2)

julia> QualityDiversity.cell_key(archive, QualityDiversity.cell_index(archive, (:amide, 3)))
(:amide, 3)
```
"""
mutable struct UnstructuredCategoricalParetoArchive{G,M,D,P,U<:DuplicatePolicy,R<:FullFrontPolicy} <: AbstractParetoArchive{G,M,D,P}
    # Cell lookup, the only thing that differs from a ParetoGridArchive: a descriptor is a
    # cell, and its ordinal is assigned when it is first seen.
    const cells::Dict{D,Int}
    const cell_keys::Vector{D}
    const max_cells::Int

    const duplicates::U
    const full_front::R
    const max_front::Int
    const reference_point::SVector{M,Float64}
    # Slot `(i - 1) * max_front + k` holds the `k`-th solution of the front of cell `i`,
    # for `k` up to `counts[i]`; the vectors grow by `max_front` when a cell is created.
    const counts::Vector{Int}
    const genotypes::Vector{G}
    const phenotypes::Vector{P}
    const fitness::Vector{SVector{M,Float64}}
    const descriptors::Vector{D}
    const volumes::Vector{Float64}
    const occupied_idx::Vector{Int}
    const versions::Vector{Int}
    volume_sum::Float64
    volume_sum_error::Float64
    max_volume::Float64
    n_solutions::Int
    const scratch::Vector{SVector{M,Float64}}
    const slices::Vector{Vector{SVector{M,Float64}}}
    const crowding::Vector{Float64}
    const order::Vector{Int}

    function UnstructuredCategoricalParetoArchive{G,M,D,P,U,R}(reference_point, capacity, max_front,
                                                   duplicates, full_front) where {G,M,D,P,U<:DuplicatePolicy,R<:FullFrontPolicy}
        M >= 2 || throw(ArgumentError("the reference point has $M entries but several objectives need at least 2"))
        all(isfinite, reference_point) || throw(ArgumentError("the reference point must be finite"))
        max_front >= 1 || throw(ArgumentError("max_front must be at least 1, got $max_front"))
        capacity >= 1 || throw(ArgumentError("capacity must be at least one cell, got $capacity"))
        duplicates isa RejectSamePhenotype && P === Nothing &&
            throw(ArgumentError("RejectSamePhenotype compares phenotypes, but the archive stores none; build it with phenotype set to the type of the phenotypes the problem returns"))
        return new{G,M,D,P,U,R}(Dict{D,Int}(), D[], Int(capacity),
                                duplicates, full_front, Int(max_front), reference_point,
                                Int[], G[], P[], SVector{M,Float64}[], D[],
                                Float64[], Int[], Int[], 0.0, 0.0, 0.0, 0,
                                Vector{SVector{M,Float64}}(undef, max_front + 1),
                                [Vector{SVector{M,Float64}}(undef, max_front + 1) for _ in 2:M],
                                Vector{Float64}(undef, max_front + 1), Vector{Int}(undef, max_front + 1))
    end
end

function UnstructuredCategoricalParetoArchive{G}(; reference_point::AbstractVector{<:Real}, capacity::Integer,
                                     max_front::Integer=50, descriptor::Type=Any,
                                     duplicates::DuplicatePolicy=RejectDuplicates(),
                                     full_front::FullFrontPolicy=RejectNewcomer(),
                                     phenotype::Type=Nothing) where {G}
    M = length(reference_point)
    return UnstructuredCategoricalParetoArchive{G,M,descriptor,phenotype,typeof(duplicates),typeof(full_front)}(
        SVector{M,Float64}(reference_point), capacity, max_front, duplicates, full_front)
end

UnstructuredCategoricalParetoArchive(; kwargs...) = UnstructuredCategoricalParetoArchive{Vector{Float64}}(; kwargs...)

function UnstructuredCategoricalParetoArchive(prob::AbstractQDProblem; reference_point::AbstractVector{<:Real},
                                  capacity::Integer, max_front::Integer=50, descriptor::Type=Any,
                                  genotype::Type=default_genotype(prob),
                                  duplicates::DuplicatePolicy=RejectDuplicates(),
                                  full_front::FullFrontPolicy=RejectNewcomer(),
                                  phenotype::Type=Nothing)
    return UnstructuredCategoricalParetoArchive{genotype}(; reference_point, capacity, max_front, descriptor,
                                              duplicates, full_front, phenotype)
end

"""
    capacity(archive::UnstructuredCategoricalParetoArchive)

The most cells the archive keeps. A memory bound, not a property of the descriptor space;
see [`UnstructuredCategoricalParetoArchive`](@ref).
"""
capacity(archive::UnstructuredCategoricalParetoArchive) = archive.max_cells

"""
    cell_index(archive::UnstructuredCategoricalParetoArchive, d) -> Int

Ordinal of the cell whose descriptor is `d`, in the order the cells were found, or `0` if
no solution with that descriptor has been added yet. Does not create a cell.
"""
cell_index(archive::UnstructuredCategoricalParetoArchive{G,M,D}, d) where {G,M,D} =
    get(archive.cells, cell_key_of(D, d), 0)

"""
    cell_key(archive::UnstructuredCategoricalParetoArchive, i) -> D

The descriptor of cell `i`, the inverse of [`cell_index`](@ref).
"""
cell_key(archive::UnstructuredCategoricalParetoArchive, i::Integer) = archive.cell_keys[i]

stored_descriptor(::UnstructuredCategoricalParetoArchive{G,M,D}, d) where {G,M,D} = cell_key_of(D, d)

descriptor_bounds(::UnstructuredCategoricalParetoArchive) =
    throw(ArgumentError("a UnstructuredCategoricalParetoArchive has no descriptor bounds: its cells are descriptor values, created as they are found"))

# The cell of `d`, created if it is new; `0` when the archive is full and `d` is unseen.
# Growing by `max_front` slots keeps the layout of a ParetoGridArchive, so the front
# machinery of pareto.jl applies unchanged.
function cell_for!(archive::UnstructuredCategoricalParetoArchive{G,M,D,P}, d) where {G,M,D,P}
    key = cell_key_of(D, d)
    i = get(archive.cells, key, 0)
    i == 0 || return i
    length(archive.cell_keys) >= archive.max_cells && return 0
    push!(archive.cell_keys, key)
    i = length(archive.cell_keys)
    archive.cells[key] = i
    push!(archive.counts, 0)
    push!(archive.volumes, 0.0)
    push!(archive.versions, 0)
    resize!(archive.genotypes, i * archive.max_front)
    resize!(archive.phenotypes, i * archive.max_front)
    resize!(archive.fitness, i * archive.max_front)
    resize!(archive.descriptors, i * archive.max_front)
    return i
end

"""
    add!(archive::UnstructuredCategoricalParetoArchive, x, ev::Evaluation) -> AddResult

Insert `x` into the front of the cell of `ev.descriptor`, creating that cell if it is the
first solution to reach it. `Rejected`, without creating a cell, when the archive already
holds `capacity` cells and the descriptor is new.
"""
function add!(archive::UnstructuredCategoricalParetoArchive{G,M,D,P}, x, ev::Evaluation) where {G,M,D,P}
    phenotype = stored_phenotype(P, ev.phenotype)
    f = objectives(archive, ev)    # throws before the archive changes
    i = cell_for!(archive, ev.descriptor)
    i == 0 && return outside_result(Float64)
    result, remove, volume = front_outcome(archive, i, f, phenotype)
    result.status == Rejected && return result
    insert_front!(archive, i, x, f, stored_descriptor(archive, ev.descriptor), phenotype, remove, volume)
    return result
end

function Base.empty!(archive::UnstructuredCategoricalParetoArchive)
    empty!(archive.cells)
    empty!(archive.cell_keys)
    empty!(archive.counts)
    empty!(archive.volumes)
    empty!(archive.versions)
    empty!(archive.genotypes)
    empty!(archive.phenotypes)
    empty!(archive.fitness)
    empty!(archive.descriptors)
    empty!(archive.occupied_idx)
    archive.volume_sum = 0.0
    archive.volume_sum_error = 0.0
    archive.max_volume = 0.0
    archive.n_solutions = 0
    return archive
end
