# Gradients from Enzyme, Mooncake and Zygote. These packages depend on the internals of Julia
# and can fail to load on a new version, so they have an environment of their own, apart from
# the tests of the package. From the root of the repository:
#
#     julia --project=test/gradient_backends -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
#     julia --project=test/gradient_backends test/gradient_backends/runtests.jl

using QualityDiversity
using DifferentiationInterface: AutoEnzyme, AutoMooncake, AutoZygote
using Enzyme: Enzyme
using ForwardDiff: ForwardDiff
using Mooncake: Mooncake
using Random: Xoshiro
using StaticArrays: SVector
using Test
using Zygote: Zygote

const QD = QualityDiversity

# Mean angle spread and hand position of a planar arm: once as a loop, once with whole-array
# operations, which Zygote needs.
function arm_loop(x)
    angle = px = py = zero(eltype(x))
    for v in x
        angle += v
        px += cos(angle)
        py += sin(angle)
    end
    return -sum(abs2, x), (px / length(x), py / length(x))
end

function arm_array(x)
    angles = cumsum(x)
    return -sum(abs2, x), (sum(cos.(angles)) / length(x), sum(sin.(angles)) / length(x))
end

# Data that evaluation reads, and a buffer that it writes to.
struct ReadsData
    weights::Matrix{Float64}
end
(f::ReadsData)(x) = (h = f.weights * x; (-sum(abs2, x), (h[1], h[2])))

struct WritesBuffer
    buffer::Vector{Float64}
end
function (f::WritesBuffer)(x)
    for i in eachindex(x)
        f.buffer[i] = x[i]^2
    end
    return -sum(f.buffer), (x[1], x[2])
end

arm_problem(f; gradient=nothing) = QDProblem(f; init=rng -> 0.3 .* randn(rng, 8), bounds=((-1, 1), (-1, 1)), gradient)

const ENZYME_REVERSE = AutoEnzyme(; mode=Enzyme.Reverse)
const ENZYME_CONST = AutoEnzyme(; mode=Enzyme.Reverse, function_annotation=Enzyme.Const)

@testset "gradient backends" begin

@testset "$(nameof(typeof(gradient)))" for (gradient, f) in ((ENZYME_REVERSE, arm_loop), (AutoMooncake(), arm_loop),
                                                             (AutoZygote(), arm_array))
    reference, prob = arm_problem(f), arm_problem(f; gradient)
    @test QD.gradient_backend(prob) === gradient
    xs = [0.3 .* randn(Xoshiro(seed), 8) for seed in 1:11]
    ev, jacobian = @inferred QD.evaluate_gradient(prob, xs[1])
    @test ev == QD.evaluate(prob, xs[1])
    @test jacobian isa Matrix{Float64}
    @test jacobian ≈ QD.evaluate_gradient(reference, xs[1])[2] rtol = 1e-12

    evs, jacobians = @inferred QD.evaluate_gradient_batch(prob, xs)
    @test evs == QD.evaluate_batch(prob, xs)
    @test all(isapprox.(jacobians, last.(QD.evaluate_gradient.(Ref(reference), xs)); rtol=1e-12))
    @test map(length, QD.evaluate_gradient_batch(prob, empty(xs))) == (0, 0)

    # The solutions of a batch can differ in length.
    mixed = [xs[1], xs[2][1:5], xs[3][1:5], xs[4]]
    @test all(isapprox.(QD.evaluate_gradient_batch(prob, mixed)[2],
                        last.(QD.evaluate_gradient.(Ref(reference), mixed)); rtol=1e-12))
end

@testset "data held by the problem" begin
    weights = randn(Xoshiro(1), 8, 8)
    x = 0.3 .* randn(Xoshiro(2), 8)
    expected = [-2x'; weights[1:2, :]]
    for gradient in (nothing, AutoMooncake(), AutoZygote(), ENZYME_CONST)
        @test QD.evaluate_gradient(arm_problem(ReadsData(weights); gradient), x)[2] ≈ expected
    end
    # Enzyme asks for an annotation rather than assume that the data is constant.
    @test_throws "function_annotation" QD.evaluate_gradient(arm_problem(ReadsData(weights); gradient=ENZYME_REVERSE), x)
    buffered = arm_problem(WritesBuffer(zeros(8)); gradient=AutoMooncake())
    @test QD.evaluate_gradient(buffered, x)[2] ≈ [-2x'; [i == j for i in 1:2, j in 1:8]]
    @test_throws "function_annotation" QD.evaluate_gradient(arm_problem(WritesBuffer(zeros(8)); gradient=ENZYME_REVERSE), x)
end

@testset "a problem type chooses its backend" begin
    struct ReverseParaboloid <: QD.AbstractQDProblem end
    QD.evaluate(::ReverseParaboloid, x) = Evaluation(-x[1]^2 - 3x[2]^2, SVector(x[1] * x[2], x[2]))
    @test QD.gradient_backend(ReverseParaboloid()) === nothing
    QD.gradient_backend(::ReverseParaboloid) = AutoMooncake()
    @test QD.evaluate_gradient(ReverseParaboloid(), [1.0, 2.0])[2] ≈ [-2.0 -12.0; 2.0 1.0; 0.0 1.0]
end

@testset "errors" begin
    prob = arm_problem(arm_loop; gradient=AutoMooncake())
    @test_throws "QDProblem computes its gradients with AutoMooncake: load DifferentiationInterface" QD.evaluate_gradient(prob, (1.0, 2.0))
    @test_throws "QDProblem computes its gradients with AutoMooncake: load DifferentiationInterface" QD.evaluate_gradient_batch(prob, [(1.0, 2.0)])
end

@testset "runs" begin
    # The backends agree up to rounding, so a short run fills the same cells.
    for algorithm in (prob -> CMAMEGA(prob; dims=(10, 10), sigma0=0.5), prob -> OMGMEGA(prob; dims=(10, 10), sigma0=0.5))
        runs = map((nothing, ENZYME_REVERSE)) do gradient
            prob = arm_problem(arm_loop; gradient)
            solve(prob, algorithm(prob); budget=300, rng=Xoshiro(1))
        end
        @test length(runs[1].archive) == length(runs[2].archive) > 0
        @test max_fitness(runs[1].archive) ≈ max_fitness(runs[2].archive)
    end
end

end
