```@meta
CurrentModule = QualityDiversity
```

# Problems

A problem scores a solution and describes it. Most users wrap a function with
[`QDProblem`](@ref) or [`StochasticQDProblem`](@ref); subtyping
[`AbstractQDProblem`](@ref) is for problems that need their own type, for example to
define [`evaluate_batch`](@ref QualityDiversity.evaluate_batch).

## Interface

```@docs
AbstractQDProblem
AbstractStochasticQDProblem
Evaluation
QualityDiversity.evaluate
QualityDiversity.evaluate_batch
QualityDiversity.random_solution
QualityDiversity.default_genotype
QualityDiversity.descriptor_bounds
QualityDiversity.descriptor_categories
QualityDiversity.fitness_offset
QualityDiversity.reference_point
QualityDiversity.evaluations_per_solution
```

## Gradients

The algorithms of differentiable quality diversity ([`CMAMEGA`](@ref),
[`CMAMAEGA`](@ref), [`OMGMEGA`](@ref)) need the gradients of the fitness and the
descriptor. Loading ForwardDiff.jl computes them for most problems. A problem can also
choose another package or give the gradients itself; see
[Choosing a gradient package](@ref gradient-packages).

```@docs
QualityDiversity.evaluate_gradient
QualityDiversity.evaluate_gradient_batch
QualityDiversity.gradient_backend
```

## Wrappers

```@docs
QDProblem
StochasticQDProblem
Sampled
SampledSpread
QualityDiversity.DescriptorSamples
QualityDiversity.Expectation
QualityDiversity.expectation
QualityDiversity.Average
QualityDiversity.Median
```

## Benchmarks

The benchmark problems live in the submodule `QualityDiversity.Benchmarks`, which
exports them; load it with `using QualityDiversity.Benchmarks`.

```@docs
QualityDiversity.Benchmarks
QualityDiversity.Benchmarks.Rastrigin
QualityDiversity.Benchmarks.Sphere
QualityDiversity.Benchmarks.BiSphere
```
