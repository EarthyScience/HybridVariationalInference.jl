
f_pop! = function(pred, θs, xPc::CA.ComponentVector{T}) where T
    S1 = xPc[Val(:s1)]
    # multiply NaN driver rows by zero - do the same in cost functions for observations
    is_valid = isfinite.(CA.getdata(S1)) 
    @row_valviews a1, a2, b, c = θs
    # convert parameters to row vectors, so both parameters and drivers are recyled to matrix 
    pred .=  is_valid .* (a1' .+  log.(a2') .* abs2.(cos.(b' .- 0.2)) .* S1.^2)
    pred
end

