
f_pop! = function(pred, θs, xPc::CA.ComponentVector{T}) where T
    S1 = xPc[Val(:s1)]
    # Replace NaN drivers by a finite value before using them, and select output with
    # ifelse rather than multiplying by mask: 0 * NaN partials would yield NaN gradients.
    is_valid = isfinite.(CA.getdata(S1)) 
    S1v = ifelse.(is_valid, S1, zero(eltype(S1)))
    @row_valviews a1, a2, b, c = θs
    # convert parameters to row vectors, so both parameters and drivers are recyled to matrix 
    pred .= a1' .+  log.(a2') .* abs2.(cos.(b' .- 0.2)) .* S1v.^2
    # mask in a separate statement: when fused into the expression above, Enzyme yielded 
    # NaN gradients with views from @row_valviews
    pred .= ifelse.(is_valid, pred, zero(eltype(pred)))
    pred
end

