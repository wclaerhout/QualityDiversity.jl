"""
    UnstructuredCategoricalArchive{G,F}(; capacity, descriptor=Any, phenotype=Nothing)
    UnstructuredCategoricalArchive(prob::AbstractQDProblem; capacity, …)

Archive with one cell per descriptor value and the highest-fitness solution in each, like a
[`CategoricalArchive`](@ref), but whose cells are **created as they are found** instead of
being listed in advance. A descriptor may be anything with `hash` and `isequal`: a tuple, a
`Symbol`, a `String`, an integer.

Use it when the values a descriptor can take are discrete and *not known before the search
runs*. A [`CategoricalArchive`](@ref) needs its `categories` up front, which is possible
only when that set can be written down; where it can, the two archives behave identically,
because a listed category and a found one are then the same cell. Where it cannot — a
scaffold, a set of building blocks, a label a generative model invents mid-run — a fixed
archive either cannot be built, or has to be padded with cells nothing reaches, and
[`coverage`](@ref) then measures the padding.

It is the single-elite counterpart of [`UnstructuredCategoricalParetoArchive`](@ref), and like every
[`CellArchive`](@ref) it works with any algorithm built on one, [`MAPElites`](@ref)
included.

It is the single-elite counterpart of [`UnstructuredCategoricalParetoArchive`](@ref) and the
categorical member of the same family as [`UnstructuredArchive`](@ref), which is also
without a fixed partition but decides whether two solutions share a cell by **Euclidean
distance** under its `novelty_threshold`, with local competition against the nearest
neighbour. This archive decides it by `isequal` on the descriptor, so there is no metric, no
threshold and no neighbour: two solutions share a cell when their descriptors are equal.

`capacity` is the most cells to keep, a **memory bound and not a statement about the
descriptor space**: once it is reached, a solution with an unseen descriptor is `Rejected`
and one in an existing cell still competes for it. [`coverage`](@ref) is therefore the
fraction of that bound in use and says nothing about how much of the space has been seen;
report [`length`](@ref) and the cells themselves instead.

`descriptor` is the descriptor type, `Any` by default; pass the concrete type for a
concretely typed archive. There is no `outside` policy: every descriptor of the right type
belongs to a cell.

[`cell_index`](@ref) gives the ordinal of a descriptor's cell **in the order the cells were
found**, or `0` for one not yet seen, and [`cell_key`](@ref) maps an ordinal back.

# Examples

```jldoctest
julia> using QualityDiversity

julia> archive = UnstructuredCategoricalArchive{Vector{Float64}}(; capacity=100, descriptor=String);

julia> QualityDiversity.add!(archive, [1.0], Evaluation(2.0, "amide")).status
NewCell::AddStatus = 1

julia> QualityDiversity.add!(archive, [2.0], Evaluation(3.0, "amide")).status
Improved::AddStatus = 2

julia> length(archive), QualityDiversity.capacity(archive)
(1, 100)

julia> QualityDiversity.cell_key(archive, QualityDiversity.cell_index(archive, "amide"))
"amide"
```
"""
mutable struct UnstructuredCategoricalArchive{G,F<:Real,D,P} <: CellArchive{G,F,D,P}
    # Cell lookup, the only thing that differs from a CategoricalArchive.
    const cells::Dict{D,Int}
    const cell_keys::Vector{D}
    const max_cells::Int
    # No descriptor can fall outside, so the policy is fixed; the field is kept because the
    # shared CellArchive methods read it.
    const outside::RejectOutside
    const occupied::BitVector
    const fitness::Vector{F}
    const descriptors::Vector{D}
    const genotypes::Vector{G}
    const phenotypes::Vector{P}
    const occupied_idx::Vector{Int}
    # Running totals, as in GridArchive.
    fitness_sum::Float64
    fitness_sum_error::Float64
    fitness_max::F

    function UnstructuredCategoricalArchive{G,F,D,P}(capacity) where {G,F<:Real,D,P}
        capacity >= 1 || throw(ArgumentError("capacity must be at least one cell, got $capacity"))
        return new{G,F,D,P}(Dict{D,Int}(), D[], Int(capacity), RejectOutside(),
                            BitVector(), F[], D[], G[], P[], Int[], 0.0, 0.0, typemin(F))
    end
end

function UnstructuredCategoricalArchive{G,F}(; capacity::Integer, descriptor::Type=Any,
                                        phenotype::Type=Nothing) where {G,F<:Real}
    return UnstructuredCategoricalArchive{G,F,descriptor,phenotype}(capacity)
end

UnstructuredCategoricalArchive{G}(; kwargs...) where {G} = UnstructuredCategoricalArchive{G,Float64}(; kwargs...)
UnstructuredCategoricalArchive(; kwargs...) = UnstructuredCategoricalArchive{Vector{Float64},Float64}(; kwargs...)

function UnstructuredCategoricalArchive(prob::AbstractQDProblem; capacity::Integer,
                                   descriptor::Type=Any,
                                   genotype::Type=default_genotype(prob),
                                   fitness::Type=Float64, phenotype::Type=Nothing)
    return UnstructuredCategoricalArchive{genotype,fitness,descriptor,phenotype}(capacity)
end

"""
    capacity(archive::UnstructuredCategoricalArchive)

The most cells the archive keeps. A memory bound, not a property of the descriptor space;
see [`UnstructuredCategoricalArchive`](@ref).
"""
capacity(archive::UnstructuredCategoricalArchive) = archive.max_cells

"""
    cell_index(archive::UnstructuredCategoricalArchive, d) -> Int

Ordinal of the cell whose descriptor is `d`, in the order the cells were found, or `0` if
no solution with that descriptor has been added yet. Does not create a cell;
[`cell_for!`](@ref) does that.
"""
cell_index(archive::UnstructuredCategoricalArchive{G,F,D}, d) where {G,F,D} =
    get(archive.cells, cell_key_of(D, d), 0)

"""
    cell_key(archive, i) -> D

The descriptor of cell `i`, the inverse of [`cell_index`](@ref).
"""
cell_key(archive::UnstructuredCategoricalArchive, i::Integer) = archive.cell_keys[i]

stored_descriptor(::UnstructuredCategoricalArchive{G,F,D}, d) where {G,F,D} = cell_key_of(D, d)

descriptor_bounds(::UnstructuredCategoricalArchive) =
    throw(ArgumentError("a UnstructuredCategoricalArchive has no descriptor bounds: its cells are descriptor values, created as they are found"))

function cell_for!(archive::UnstructuredCategoricalArchive{G,F,D,P}, d) where {G,F,D,P}
    key = cell_key_of(D, d)
    i = get(archive.cells, key, 0)
    i == 0 || return i
    length(archive.cell_keys) >= archive.max_cells && return 0
    push!(archive.cell_keys, key)
    i = length(archive.cell_keys)
    archive.cells[key] = i
    push!(archive.occupied, false)
    resize!(archive.fitness, i)
    resize!(archive.descriptors, i)
    resize!(archive.genotypes, i)
    resize!(archive.phenotypes, i)
    return i
end

function Base.empty!(archive::UnstructuredCategoricalArchive{G,F}) where {G,F}
    empty!(archive.cells)
    empty!(archive.cell_keys)
    empty!(archive.occupied)
    empty!(archive.fitness)
    empty!(archive.descriptors)
    empty!(archive.genotypes)
    empty!(archive.phenotypes)
    empty!(archive.occupied_idx)
    archive.fitness_sum = 0.0
    archive.fitness_sum_error = 0.0
    archive.fitness_max = typemin(F)
    return archive
end
