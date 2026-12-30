module QualityDiversityDifferentiationInterfaceExt

using DifferentiationInterface: jacobian, prepare_jacobian
using QualityDiversity: QualityDiversity, AbstractQDProblem, evaluate

# The function that the backends differentiate: the fitness and descriptor components as a
# `Vector`, which every backend supports; Mooncake refuses an `SVector`.
#
# The problem is part of the function and not a `Constant` context of
# DifferentiationInterface: a backend that needs to know whether the data of the problem is
# constant, such as Enzyme, then asks the user instead of assuming it.
values_vector(prob, x) = collect(QualityDiversity.differentiable_values(prob, x))
differentiated(prob) = Base.Fix1(values_vector, prob)

# The type of a Jacobian is not inferred for every backend, so it is asserted here.
function as_matrix(jac, x)
    M = Matrix{promote_type(Float64, eltype(x))}
    return convert(M, jac)::M
end

function QualityDiversity.interface_evaluate_gradient(backend, prob::AbstractQDProblem, x::AbstractVector{<:Real})
    ev = evaluate(prob, x)
    return ev, as_matrix(jacobian(differentiated(prob), backend, x), x)
end

function QualityDiversity.interface_evaluate_gradient_batch(backend, prob::AbstractQDProblem,
                                                            xs::AbstractVector{<:AbstractVector{<:Real}})
    Base.require_one_based_indexing(xs)
    evs = Vector{Base.promote_op(evaluate, typeof(prob), eltype(xs))}(undef, length(xs))
    jacobians = Vector{Matrix{promote_type(Float64, eltype(eltype(xs)))}}(undef, length(xs))
    isempty(xs) && return evs, jacobians
    # A preparation holds memory that differentiation writes to, so every task has its own.
    Threads.@threads for part in collect(Iterators.partition(eachindex(xs), cld(length(xs), Threads.nthreads())))
        differentiate_part!(evs, jacobians, backend, prob, xs, part)
    end
    return evs, jacobians
end

function differentiate_part!(evs, jacobians, backend, prob, xs, part)
    f = differentiated(prob)
    prepared = first(part)
    preparation = prepare_jacobian(f, backend, xs[prepared])
    for i in part
        # A preparation is valid for solutions of one size.
        if axes(xs[i]) != axes(xs[prepared])
            prepared = i
            preparation = prepare_jacobian(f, backend, xs[i])
        end
        evs[i] = evaluate(prob, xs[i])
        jacobians[i] = as_matrix(jacobian(f, preparation, backend, xs[i]), xs[i])
    end
    return nothing
end

end
