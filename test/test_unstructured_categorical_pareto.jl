using Test
using Random: Xoshiro
using StaticArrays
using QualityDiversity
using QualityDiversity: add!, add_batch!, cell_index, cell_key, capacity, coverage, elites,
    sample_elites, n_solutions, qd_score, max_hypervolume, global_hypervolume, max_scores,
    reference_point, stored_descriptor, Rejected, NewCell, Improved, RejectDuplicates,
    KeepDuplicates, RejectSamePhenotype, RejectNewcomer, ReplaceCrowded, metrics_record

cpa(; kwargs...) = UnstructuredCategoricalParetoArchive{Vector{Float64}}(;
    reference_point=[0.0, 0.0], capacity=100, descriptor=Tuple{Symbol,Int}, kwargs...)

@testset "UnstructuredCategoricalParetoArchive" begin
    @testset "cells appear as they are found" begin
        a = cpa()
        @test length(a) == 0
        @test n_solutions(a) == 0
        @test cell_index(a, (:amide, 1)) == 0          # nothing created by a query
        @test length(a) == 0

        @test add!(a, [1.0], Evaluation([2.0, 1.0], (:amide, 1))).status == NewCell
        @test length(a) == 1
        i = cell_index(a, (:amide, 1))
        @test i == 1
        @test cell_key(a, i) == (:amide, 1)

        @test add!(a, [2.0], Evaluation([1.0, 1.0], (:suzuki, 2))).status == NewCell
        @test length(a) == 2
        @test cell_index(a, (:suzuki, 2)) == 2
        @test n_solutions(a) == 2
    end

    @testset "a cell keeps a front, not one elite" begin
        a = cpa()
        add!(a, [1.0], Evaluation([2.0, 1.0], (:amide, 1)))
        # neither dominates the other, so both belong in the cell's front
        @test add!(a, [2.0], Evaluation([1.0, 2.0], (:amide, 1))).status == Improved
        @test length(a) == 1
        @test n_solutions(a) == 2
        # dominated by the first: refused
        @test add!(a, [3.0], Evaluation([0.5, 0.5], (:amide, 1))).status == Rejected
        @test n_solutions(a) == 2
        # dominates both: they go, it stays
        @test add!(a, [4.0], Evaluation([3.0, 3.0], (:amide, 1))).status == Improved
        @test n_solutions(a) == 1
    end

    @testset "identical to a grid archive where a grid can be written down" begin
        # Descriptors on 1:4 x 1:4, which a grid CAN enumerate, so the two must agree.
        ref = [0.0, 0.0]
        grid = ParetoGridArchive{Vector{Float64}}((4, 4), ((0.5, 4.5), (0.5, 4.5));
                                                  reference_point=ref, max_front=5)
        cat = UnstructuredCategoricalParetoArchive{Vector{Float64}}(; reference_point=ref, capacity=1000,
                                                        max_front=5, descriptor=Tuple{Int,Int})
        rng = Xoshiro(7)
        for k in 1:600
            d = (rand(rng, 1:4), rand(rng, 1:4))
            f = [rand(rng), rand(rng)]
            rg = add!(grid, [Float64(k)], Evaluation(f, [d[1], d[2]]))
            rc = add!(cat, [Float64(k)], Evaluation(f, d))
            @test rg.status == rc.status
            @test rg.improvement ≈ rc.improvement
        end
        @test length(grid) == length(cat)
        @test n_solutions(grid) == n_solutions(cat)
        @test qd_score(grid) ≈ qd_score(cat)
        @test global_hypervolume(grid) ≈ global_hypervolume(cat)
        @test max_hypervolume(grid) ≈ max_hypervolume(cat)
        @test sort(collect(max_scores(grid))) ≈ sort(collect(max_scores(cat)))
        # the same genotypes are stored, cell by cell
        gset = Set((Tuple(Int.(ev.descriptor)), x) for (x, ev) in elites(grid))
        cset = Set((ev.descriptor, x) for (x, ev) in elites(cat))
        @test gset == cset
    end

    @testset "capacity bounds cells, not solutions" begin
        a = cpa(capacity=2)
        @test add!(a, [1.0], Evaluation([1.0, 1.0], (:a, 1))).status == NewCell
        @test add!(a, [2.0], Evaluation([1.0, 1.0], (:b, 2))).status == NewCell
        @test length(a) == 2
        # a third cell does not fit
        @test add!(a, [3.0], Evaluation([5.0, 5.0], (:c, 3))).status == Rejected
        @test length(a) == 2
        @test cell_index(a, (:c, 3)) == 0
        # but an existing cell still takes solutions
        @test add!(a, [4.0], Evaluation([2.0, 2.0], (:a, 1))).status == Improved
        @test capacity(a) == 2
        @test coverage(a) == 1.0
    end

    @testset "duplicate policies carry over" begin
        # RejectDuplicates refuses a different solution that ties
        a = cpa(duplicates=RejectDuplicates())
        add!(a, [1.0], Evaluation([1.0, 1.0], (:a, 1)))
        @test add!(a, [2.0], Evaluation([1.0, 1.0], (:a, 1))).status == Rejected

        # RejectSamePhenotype keeps the tied-but-different one and refuses the copy
        b = UnstructuredCategoricalParetoArchive{Vector{Float64}}(;
            reference_point=[0.0, 0.0], capacity=10, descriptor=Tuple{Symbol,Int},
            duplicates=RejectSamePhenotype(), phenotype=Vector{Int})
        add!(b, [1.0], Evaluation([1.0, 1.0], (:a, 1), [1, 2]))
        @test add!(b, [2.0], Evaluation([1.0, 1.0], (:a, 1), [3, 4])).status == Improved
        @test add!(b, [3.0], Evaluation([1.0, 1.0], (:a, 1), [1, 2])).status == Rejected
        @test n_solutions(b) == 2

        # and it is refused at construction when no phenotype is stored
        @test_throws ArgumentError cpa(duplicates=RejectSamePhenotype())
    end

    @testset "max_front and the full-front policy" begin
        a = cpa(max_front=2, full_front=RejectNewcomer())
        add!(a, [1.0], Evaluation([3.0, 1.0], (:a, 1)))
        add!(a, [2.0], Evaluation([1.0, 3.0], (:a, 1)))
        @test n_solutions(a) == 2
        # a third non-dominated point does not fit and is refused
        @test add!(a, [3.0], Evaluation([2.0, 2.0], (:a, 1))).status == Rejected
        @test n_solutions(a) == 2

        b = cpa(max_front=2, full_front=ReplaceCrowded())
        add!(b, [1.0], Evaluation([3.0, 1.0], (:a, 1)))
        add!(b, [2.0], Evaluation([1.0, 3.0], (:a, 1)))
        add!(b, [3.0], Evaluation([2.0, 2.0], (:a, 1)))
        @test n_solutions(b) == 2
    end

    @testset "elites, sampling and emptying" begin
        a = cpa()
        @test_throws ArgumentError sample_elites(Xoshiro(1), a, 3)
        add!(a, [1.0], Evaluation([2.0, 1.0], (:a, 1)))
        add!(a, [2.0], Evaluation([1.0, 2.0], (:b, 2)))
        @test Set(ev.descriptor for (_, ev) in elites(a)) == Set([(:a, 1), (:b, 2)])
        @test length(sample_elites(Xoshiro(1), a, 5)) == 5
        @test all(x -> x in ([1.0], [2.0]), sample_elites(Xoshiro(1), a, 5))

        empty!(a)
        @test length(a) == 0
        @test n_solutions(a) == 0
        @test cell_index(a, (:a, 1)) == 0
        @test qd_score(a) == 0.0
        # and it can be refilled, numbering cells afresh
        @test add!(a, [9.0], Evaluation([1.0, 1.0], (:b, 2))).status == NewCell
        @test cell_index(a, (:b, 2)) == 1
    end

    @testset "errors and odd input" begin
        a = cpa()
        @test_throws ArgumentError add!(a, [1.0], Evaluation([NaN, 1.0], (:a, 1)))
        @test_throws ArgumentError add!(a, [1.0], Evaluation([1.0], (:a, 1)))       # wrong M
        @test length(a) == 0                                                         # nothing changed
        @test_throws ArgumentError UnstructuredCategoricalParetoArchive{Vector{Float64}}(;
            reference_point=[0.0], capacity=10)                                      # one objective
        @test_throws ArgumentError cpa(capacity=0)
        @test_throws ArgumentError cpa(max_front=0)
        @test_throws ArgumentError QualityDiversity.descriptor_bounds(a)
        @test reference_point(a) == SVector(0.0, 0.0)
    end

    @testset "invalid input leaves no empty cells" begin
        good = Evaluation([1.0, 1.0], "x", "p")
        for bad in (Evaluation([NaN, 1.0], "y", "p"), Evaluation([1.0, 1.0], "y"), Evaluation([1.0, 1.0], 3, "p"))
            a = cpa(capacity=1, descriptor=String, phenotype=String)
            @test_throws ArgumentError add!(a, [1.0], bad)
            @test_throws ArgumentError add_batch!(a, [[1.0], [2.0]], [good, bad])
            @test length(a) == 0
            @test cell_index(a, "x") == cell_index(a, "y") == 0
            # The capacity is still free, for one solution or a batch.
            @test add_batch!(a, [[1.0]], [good])[1].status == QualityDiversity.NewCell
            @test cell_key(a, 1) == "x"
        end
    end

    @testset "works with MOME" begin
        # `categories` so the problem returns Tuple descriptors, as a categorically keyed
        # archive takes; two objectives, so the archive keeps a front per cell.
        prob = QDProblem(x -> ([sum(x), -sum(abs2, x)],
                               (clamp(round(Int, 4x[1]), 0, 4), clamp(round(Int, 4x[2]), 0, 4)));
                         init=rng -> rand(rng, 2), categories=(0:4, 0:4))
        archive = UnstructuredCategoricalParetoArchive{Vector{Float64}}(;
            reference_point=[-10.0, -10.0], capacity=200, max_front=4,
            descriptor=Tuple{Int,Int})
        res = solve(prob, MOME(archive; variation=GaussianMutation(0.1), batch_size=16);
                    budget=400, rng=Xoshiro(5))
        @test length(res.archive) > 1
        @test n_solutions(res.archive) >= length(res.archive)
    end

    @testset "a descriptor type that no grid could enumerate" begin
        # Strings of unbounded length: the case the archive exists for.
        a = UnstructuredCategoricalParetoArchive{Vector{Float64}}(; reference_point=[0.0, 0.0],
                                                      capacity=50, descriptor=String)
        for (k, s) in enumerate(["amide", "suzuki;amide", "heck;suzuki;amide"])
            @test add!(a, [Float64(k)], Evaluation([Float64(k), 1.0], s)).status == NewCell
        end
        @test length(a) == 3
        @test cell_key(a, cell_index(a, "suzuki;amide")) == "suzuki;amide"
        rec = metrics_record(a, 3, 0)
        @test rec.n_solutions == 3
        @test rec.qd_score ≈ qd_score(a)
    end
end
