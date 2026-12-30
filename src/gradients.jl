"""
    evaluate_gradient(prob::AbstractQDProblem, x) -> (Evaluation, jacobian)

The [`Evaluation`](@ref) of the solution `x` together with the gradients of its fitness and
descriptor, for the algorithms of differentiable quality diversity ([`CMAMEGA`](@ref),
[`CMAMAEGA`](@ref), [`OMGMEGA`](@ref)). Optional: only those algorithms call it.

`x` is a real vector of length `n` and the descriptor has `N` dimensions. `jacobian` is an
`(N + 1) × n` matrix whose first row is the gradient of the fitness and whose row `j + 1` is
the gradient of descriptor component `j`. The fitness is a single real number.

The default differentiates `evaluate(prob, x)` with ForwardDiff.jl, which must be loaded
(`using ForwardDiff`). The code of the problem must then compute in the number type of
`x` rather than convert its entries to `Float64`, since ForwardDiff passes vectors of dual
numbers; a [`QDProblem`](@ref) does, if its function does. ForwardDiff suits
solutions with few entries; [`gradient_backend`](@ref QualityDiversity.gradient_backend)
chooses another package, such as one with reverse mode for solutions with many entries. A problem defines this method
itself to give its gradients in closed form, which is faster.
[`Sphere`](@ref QualityDiversity.Benchmarks.Sphere) and
[`Rastrigin`](@ref QualityDiversity.Benchmarks.Rastrigin) define it in closed form. Stochastic problems have no gradient.

# Example

```jldoctest
julia> using QualityDiversity, ForwardDiff

julia> prob = QDProblem(x -> (-sum(abs2, x), (x[1], 2x[2]));
                        init = rng -> randn(rng, 2), bounds = ((-3, 3), (-6, 6)));

julia> ev, jacobian = QualityDiversity.evaluate_gradient(prob, [1.0, 2.0]);

julia> ev.fitness
-5.0

julia> jacobian
3×2 Matrix{Float64}:
 -2.0  -4.0
  1.0   0.0
  0.0   2.0
```
"""
function evaluate_gradient end

evaluate_gradient(prob::AbstractQDProblem, x) = evaluate_gradient_with(gradient_backend(prob), prob, x)

function evaluate_gradient(prob::AbstractStochasticQDProblem, x)
    throw(ArgumentError("$(nameof(typeof(prob))) is a stochastic problem, which has no gradient; differentiable quality diversity takes deterministic problems"))
end

"""
    gradient_backend(prob::AbstractQDProblem)

The automatic-differentiation package that the default
[`evaluate_gradient`](@ref QualityDiversity.evaluate_gradient) uses for `prob`. Optional: the
default, `nothing`, is ForwardDiff.jl, called directly. Any other value is a backend of
[DifferentiationInterface.jl](https://juliadiff.org/DifferentiationInterface.jl/DifferentiationInterface/stable/),
such as `AutoMooncake()`; that package and the one it names must be loaded.

A [`QDProblem`](@ref) takes it as the keyword `gradient`. Any other problem type defines the
method:

```julia
using DifferentiationInterface, Mooncake
QualityDiversity.gradient_backend(::MyProblem) = AutoMooncake()
```

A problem that defines `evaluate_gradient` itself should not define `gradient_backend`: the
default [`evaluate_gradient_batch`](@ref QualityDiversity.evaluate_gradient_batch) uses the
backend for the whole batch.

The guide compares the packages in [Choosing a gradient package](@ref gradient-packages).
Two settings of Enzyme matter:

- `AutoEnzyme()` computes a Jacobian in forward mode. Pass `mode=Enzyme.Reverse` for
  reverse mode.
- Enzyme stops with an error for a problem that holds data, such as an array that `f` captures.
  `function_annotation=Enzyme.Const` declares that data constant. Use it only if evaluating
  the problem never writes to the data: Enzyme then returns wrong gradients without an error.
"""
function gradient_backend end

gradient_backend(::AbstractQDProblem) = nothing

evaluate_gradient_with(::Nothing, prob, x) = forwarddiff_evaluate_gradient(prob, x)
evaluate_gradient_with(backend, prob, x) = interface_evaluate_gradient(backend, prob, x)

# `evaluate_gradient` and `evaluate_gradient_batch` by DifferentiationInterface, whose
# extension defines more specific methods.
interface_evaluate_gradient(backend, prob, x) = throw_no_interface(backend, prob)
interface_evaluate_gradient_batch(backend, prob, xs) = throw_no_interface(backend, prob)

function throw_no_interface(backend, prob)
    throw(ArgumentError("$(nameof(typeof(prob))) computes its gradients with $(nameof(typeof(backend))): load DifferentiationInterface (`using DifferentiationInterface`) and the package that the backend names, and give solutions that are real vectors"))
end

# `evaluate_gradient` by ForwardDiff, whose extension defines a more specific method.
function forwarddiff_evaluate_gradient(prob, x)
    name = nameof(typeof(prob))
    throw(ArgumentError("$name has no gradient: load ForwardDiff (`using ForwardDiff`) to differentiate it automatically, or define QualityDiversity.evaluate_gradient(prob::$name, x)"))
end

# The fitness followed by the descriptor components of `x`, as one vector: the function
# whose Jacobian `evaluate_gradient` returns. A static vector for a static descriptor, so
# that the passes of ForwardDiff allocate nothing for it.
differentiable_values(prob::AbstractQDProblem, x) = (ev = evaluate(prob, x); stack_values(ev.fitness, ev.descriptor))

stack_values(fitness::Real, descriptor::SVector) = pushfirst(descriptor, fitness)

stack_values(fitness::Real, descriptor) = [fitness; collect(descriptor)]

function stack_values(fitness, descriptor)
    throw(ArgumentError("differentiable quality diversity needs a single real fitness, got a $(typeof(fitness))"))
end

"""
    evaluate_gradient_batch(prob::AbstractQDProblem, xs) -> (evaluations, jacobians)

[`evaluate_gradient`](@ref QualityDiversity.evaluate_gradient) for every solution in `xs`:
a vector of [`Evaluation`](@ref)s and a vector of Jacobian matrices, in the order of `xs`.
Optional: the default calls `evaluate_gradient` on each solution in parallel with
`Threads.@threads`, so it must be thread-safe. With a
[`gradient_backend`](@ref QualityDiversity.gradient_backend) every thread instead prepares
the backend once and reuses that for its part of the batch. A problem specializes it to
differentiate a batch at once. Every solution counts as one evaluation against the budget of a run.
"""
function evaluate_gradient_batch end

evaluate_gradient_batch(prob::AbstractQDProblem, xs::AbstractVector) =
    evaluate_gradient_batch_with(gradient_backend(prob), prob, xs)

evaluate_gradient_batch_with(backend, prob, xs) = interface_evaluate_gradient_batch(backend, prob, xs)

function evaluate_gradient_batch_with(::Nothing, prob, xs)
    Base.require_one_based_indexing(xs)
    T = Base.promote_op(evaluate_gradient, typeof(prob), eltype(xs))
    pairs = Vector{T}(undef, length(xs))
    Threads.@threads for i in eachindex(xs)
        pairs[i] = evaluate_gradient(prob, xs[i])
    end
    return map(first, pairs), map(last, pairs)
end

# Checks that the Jacobian of a solution with `n` entries and `N` descriptor dimensions has
# one row per function and one column per entry, and is finite.
function check_jacobian(jacobian, N, n)
    size(jacobian) == (N + 1, n) ||
        throw(ArgumentError("the Jacobian of a solution with $n entries and $N descriptor dimensions must be $(N + 1)×$n, one row for the fitness and one per descriptor dimension, but it is $(join(size(jacobian), "×"))"))
    all(isfinite, jacobian) || throw(ArgumentError("the Jacobian has entries that are not finite"))
    return nothing
end

# Divides every row of `jacobian` by its length, so that each function weighs the same in a
# step; a zero row stays zero.
function normalize_rows!(jacobian::AbstractMatrix)
    for r in axes(jacobian, 1)
        row = view(jacobian, r, :)
        row ./= norm(row) + GRADIENT_EPSILON
    end
    return jacobian
end

# Added to the length of a gradient before dividing by it, as pyribs does.
const GRADIENT_EPSILON = 1e-8
