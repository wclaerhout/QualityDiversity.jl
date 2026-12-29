using Test
using Random: Xoshiro
using QualityDiversity
using QualityDiversity: add!, add_batch!, cell_index, cell_key, cell_for!, capacity, coverage,
    elites, sample_elites, qd_score, max_fitness, mean_fitness, stored_descriptor,
    Rejected, NewCell, Improved, descriptor_bounds

gca(; kwargs...) = UnstructuredCategoricalArchive{Vector{Float64},Float64}(;
    capacity=100, descriptor=Tuple{Symbol,Int}, kwargs...)

@testset "UnstructuredCategoricalArchive" begin
    @testset "cells appear as they are found" begin
        a = gca()
        @test length(a) == 0
        @test cell_index(a, (:amide, 1)) == 0      # a query creates nothing
        @test length(a) == 0

        @test add!(a, [1.0], Evaluation(2.0, (:amide, 1))).status == NewCell
        @test length(a) == 1
        @test cell_key(a, cell_index(a, (:amide, 1))) == (:amide, 1)

        # one elite per cell: a better solution replaces, a worse one is refused
        @test add!(a, [2.0], Evaluation(3.0, (:amide, 1))).status == Improved
        @test add!(a, [3.0], Evaluation(1.0, (:amide, 1))).status == Rejected
        @test length(a) == 1
        @test max_fitness(a) == 3.0
    end

    @testset "identical to CategoricalArchive where the categories can be listed" begin
        cats = (1:4, [:a, :b, :c])
        fixed = CategoricalArchive{Vector{Float64},Float64}(cats)
        grow = UnstructuredCategoricalArchive{Vector{Float64},Float64}(;
            capacity=1000, descriptor=Tuple{Int,Symbol})
        rng = Xoshiro(11)
        for k in 1:500
            d = (rand(rng, 1:4), rand(rng, [:a, :b, :c]))
            f = rand(rng)
            rf = add!(fixed, [Float64(k)], Evaluation(f, d))
            rg = add!(grow, [Float64(k)], Evaluation(f, d))
            @test rf.status == rg.status
            @test rf.improvement ≈ rg.improvement
        end
        @test length(fixed) == length(grow)
        @test qd_score(fixed) ≈ qd_score(grow)
        @test max_fitness(fixed) ≈ max_fitness(grow)
        @test mean_fitness(fixed) ≈ mean_fitness(grow)
        @test Set((ev.descriptor, x) for (x, ev) in elites(fixed)) ==
              Set((ev.descriptor, x) for (x, ev) in elites(grow))
    end

    @testset "batch insertion matches one at a time" begin
        one = gca()
        batch = gca()
        rng = Xoshiro(3)
        xs = [[Float64(k)] for k in 1:200]
        evs = [Evaluation(rand(rng), (rand(rng, [:p, :q, :r]), rand(rng, 1:3))) for _ in 1:200]
        for (x, ev) in zip(xs, evs)
            add!(one, x, ev)
        end
        add_batch!(batch, xs, evs)
        @test length(one) == length(batch)
        @test qd_score(one) ≈ qd_score(batch)
        @test Set((ev.descriptor, x) for (x, ev) in elites(one)) ==
              Set((ev.descriptor, x) for (x, ev) in elites(batch))
    end

    @testset "capacity bounds the cells" begin
        a = gca(capacity=2)
        @test add!(a, [1.0], Evaluation(1.0, (:a, 1))).status == NewCell
        @test add!(a, [2.0], Evaluation(1.0, (:b, 2))).status == NewCell
        @test add!(a, [3.0], Evaluation(9.0, (:c, 3))).status == Rejected   # no room for a cell
        @test length(a) == 2
        @test cell_index(a, (:c, 3)) == 0
        @test add!(a, [4.0], Evaluation(5.0, (:a, 1))).status == Improved   # existing cell still open
        @test capacity(a) == 2
        @test coverage(a) == 1.0
    end

    @testset "the hook is what makes it grow" begin
        a = gca()
        @test cell_for!(a, (:z, 9)) == 1       # creates
        @test cell_index(a, (:z, 9)) == 1      # now findable
        @test cell_for!(a, (:z, 9)) == 1       # idempotent
        @test length(a) == 0                   # created but unoccupied: no elite yet
        # a fixed-cell archive inherits the default hook unchanged
        fixed = CategoricalArchive((1:2, [:a]))
        @test cell_for!(fixed, (1, :a)) == cell_index(fixed, (1, :a))
    end

    @testset "works with MAP-Elites" begin
        # `categories` so the problem returns Tuple descriptors, which is what a
        # categorically keyed archive takes; `bounds` would return an SVector.
        prob = QDProblem(x -> (sum(x), (clamp(round(Int, 4x[1]), 0, 4), clamp(round(Int, 4x[2]), 0, 4)));
                         init=rng -> rand(rng, 2), categories=(0:4, 0:4))
        archive = UnstructuredCategoricalArchive{Vector{Float64},Float64}(;
            capacity=500, descriptor=Tuple{Int,Int})
        alg = MAPElites(archive; variation=GaussianMutation(0.1), batch_size=16)
        res = solve(prob, alg; budget=400, rng=Xoshiro(5))
        @test length(res.archive) > 1
        @test all(ev.descriptor isa Tuple{Int,Int} for (_, ev) in elites(res.archive))
    end

    @testset "emptying and errors" begin
        a = gca()
        add!(a, [1.0], Evaluation(1.0, (:a, 1)))
        empty!(a)
        @test length(a) == 0
        @test cell_index(a, (:a, 1)) == 0
        @test qd_score(a) == 0.0
        @test add!(a, [2.0], Evaluation(1.0, (:b, 2))).status == NewCell
        @test cell_index(a, (:b, 2)) == 1       # numbering starts again

        @test_throws ArgumentError gca(capacity=0)
        @test_throws ArgumentError descriptor_bounds(a)
    end

    @testset "invalid input leaves no empty cells" begin
        good = Evaluation(1.0, "x", "p")
        for bad in (Evaluation(NaN, "y", "p"), Evaluation(1.0, "y"), Evaluation(1.0, 3, "p"))
            a = gca(capacity=1, descriptor=String, phenotype=String)
            @test_throws ArgumentError add!(a, [1.0], bad)
            @test_throws ArgumentError add_batch!(a, [[1.0], [2.0]], [good, bad])
            @test length(a) == 0
            @test cell_index(a, "x") == cell_index(a, "y") == 0
            # The capacity is still free, for one solution or a batch.
            @test add_batch!(a, [[1.0]], [good])[1].status == QualityDiversity.NewCell
            @test cell_key(a, 1) == "x"
        end
    end

    @testset "a descriptor the archive is not keyed for says so" begin
        a = gca()                       # keyed by Tuple{Symbol,Int}
        err = try add!(a, [1.0], Evaluation(1.0, (1.5, 2.5))); nothing catch e; e end
        @test err isa ArgumentError
        @test occursin("cannot be a cell key", err.msg)
        @test length(a) == 0
    end

    @testset "a descriptor type no fixed archive could list" begin
        a = UnstructuredCategoricalArchive{Vector{Float64},Float64}(; capacity=50, descriptor=String)
        for (k, s) in enumerate(["amide", "suzuki;amide", "heck;suzuki;amide"])
            @test add!(a, [Float64(k)], Evaluation(Float64(k), s)).status == NewCell
        end
        @test length(a) == 3
        @test cell_key(a, cell_index(a, "heck;suzuki;amide")) == "heck;suzuki;amide"
    end
end
