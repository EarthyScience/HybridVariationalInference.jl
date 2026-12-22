using Test
using HybridVariationalInference
import HybridVariationalInference as HVI
import HybridVariationalInference as CP
using ComponentArrays: ComponentArrays as CA
import Random: randn!

#import Zygote
import DifferentiationInterface as DI
import Enzyme
import ForwardDiff
di_backend = DI.AutoEnzyme(; function_annotation=Enzyme.Duplicated)
di_backend_rt = DI.AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse), function_annotation=Enzyme.Duplicated)
chunksize = 8 # same chunk for AD backend and DiffCache of applicator, avoids resizing
di_backend_fd = DI.AutoForwardDiff(; chunksize)

using MLDataDevices
#import CUDA, cuDNN, GPUArraysCore

f_pop_fin! = function(pred, θs, xPc::CA.ComponentVector{T}, datarow_valid::AbstractVector{Bool}) where T
    S1 = xPc[Val(:s1)]
    # Return zero prediction for rows with NaN drivers, do the same for observations
    # Replace NaN drivers by a finite value before using them, and select output with
    # ifelse rather than multiplying by mask: 0 * NaN partials would yield NaN gradients.
    S1v = ifelse.(datarow_valid, S1, zero(eltype(S1)))
    @row_valviews a1, a2, b, c = θs
    # convert parameters to row vectors, so both parameters and drivers are recycled to matrix 
    pred .= a1' .+  log.(a2') .* abs2.(cos.(b' .- 0.2)) .* S1v.^2
    # mask in a separate statement: when fused into the expression above, Enzyme yielded 
    # NaN gradients with views from @row_valviews
    pred .= ifelse.(datarow_valid, pred, zero(eltype(pred)))
    pred
end

# test model returning NaN, that are handled in cost function
f_pop! = function(pred, θs, xPc::CA.ComponentVector{T}, datarow_valid::AbstractVector{Bool}) where T
    S1v = xPc[Val(:s1)]
    @row_valviews a1, a2, b, c = θs
    pred .= a1' .+  log.(a2') .* abs2.(cos.(b' .- 0.2)) .* S1v.^2
    pred
end

fsum = (θPM, g, xPvec, datarow_valid) -> sum(apply_model(g, θPM.θsP, θPM.θsI, xPvec, datarow_valid))
fsum_finite = (θPM, g, xPvec, datarow_valid) -> begin
    local pred
    pred = apply_model(g, θPM.θsP, θPM.θsI, xPvec, datarow_valid)
    sum(x -> isfinite(x) ? x : zero(x), pred)
end

() -> begin
    include("test/test_scratch.jl")
end

@testset "PBMPopulationApplicator" begin
    n_obs = 3
    n_site = 5
    n_MC = 4
    xPvec = CA.ComponentVector(s1 = 1.0:n_obs, s2 = 10.0 .+ (1.0:n_obs))
    xPc = xPvec .* ones(n_site)' .+ abs2.(randn(2 * n_obs, n_site) .* 0.1)
    datarow_valid = CA.getdata(isfinite.(xPc[Val(:s1),:]))
    θP = CA.ComponentVector(b=3.0)
    θI = CA.ComponentVector(a1=2.0,a2=1.0)
    θFix  = CA.ComponentVector(c=1.5)
    #
    θsI = (θI .* ones(n_MC)') .+ abs2.(randn(length(θI), n_MC) .* 0.1)
    axθ = (CA.getaxes(θP)[1], CA.getaxes(θI)[1], CA.getaxes(θFix)[1])
    θsP = (θP .* ones(n_MC)')
    θsFix = (θFix .* ones(n_MC)')
    θc = CP.VcatCAs(axθ, CA.getdata(θsP), CA.getdata(θsI), CA.getdata(θsFix))    
    pred = Matrix{Float64}(undef, n_obs, n_MC)
    pred1 = copy(f_pop!(pred, θc, xPc[:,1], datarow_valid[:,1]))
    g_fin = PBMPopulationApplicator(f_pop_fin!, n_MC; θP, θI, θFix, xPvec, 
        diffchunk = ForwardDiff.Chunk(chunksize))
    g = PBMPopulationApplicator(f_pop!, n_MC; θP, θI, θFix, xPvec, 
        diffchunk = ForwardDiff.Chunk(chunksize))
    # single site (xP Vector), several MC (P and Ms Matrix)
    HVI.apply_model!(randn!(pred), g, θsP, θsI, xPc[:,1], datarow_valid[:,1])
    @test pred ≈ pred1
    pred2 = HVI.apply_model(g, θsP, θsI, xPc[:,1], datarow_valid[:,1])
    @test pred2 ≈ pred1
    # given only single θP
    HVI.apply_model!(randn!(pred), g, θP, θsI, xPc[:,1], datarow_valid[:,1])
    @test pred ≈ pred1
    pred2 = HVI.apply_model(g, θP, θsI, xPc[:,1], datarow_valid[:,1])
    @test pred2 ≈ pred1

    # single array of active parameters: ForwardDiff requires an AbstractArray
    #θPM = CA.ComponentVector(θsP = CA.getdata(θsP), θsI = CA.getdata(θsI))
    θPM = CA.ComponentVector(θsP = CA.getdata(θP), θsI = CA.getdata(θsI))
    grPs_fd = DI.gradient(fsum, di_backend_fd, θPM, DI.Constant(g), DI.Constant(xPc[:,1]), DI.Constant(datarow_valid[:,1]))
    @test all(isfinite, grPs_fd)
    # MAYBE: test also with Enzyme backend in addition to ForwardDiff
    #   will need stronger measures for NaN handling because multiplies with primal
    () -> begin
        grPs = DI.gradient(fsum, di_backend_rt, θPM, DI.Constant(g), DI.Constant(xPc[:,1]), DI.Constant(datarow_valid[:,1]))
        #grPs = DI.gradient(fsum, di_backend, θPM, DI.Constant(g), DI.Constant(xPc[:,1]))
        @test grPs_fd.θsP ≈ grPs.θsP
        @test grPs_fd.θsI ≈ grPs.θsI
    end
    # single θP is viewed repeated across MC columns: gradient must equal the sum across
    # columns of the gradient with θP repeated as a matrix
    θPMm = CA.ComponentVector(θsP = CA.getdata(θsP), θsI = CA.getdata(θsI))
    grPs_m = DI.gradient(fsum, di_backend_fd, θPMm, DI.Constant(g), DI.Constant(xPc[:,1]), DI.Constant(datarow_valid[:,1]))
    @test grPs_fd.θsP ≈ vec(sum(grPs_m.θsP; dims=2))
    @test grPs_fd.θsI ≈ grPs_m.θsI

    xPc_NaN = copy(xPc); xPc_NaN[2:3,1] .= NaN
    @testset "is_xP_finite" begin
        datarow_valid_NaN = CP.is_xP_finite(xPc_NaN[:,1])
        @test datarow_valid_NaN == [true, false, false]
        datarow_valid_NaN .= false
        CP.is_xP_finite!(datarow_valid_NaN, xPc_NaN[:,1])
        @test datarow_valid_NaN == [true, false, false]
        datarow_valid_NaN = CP.is_xP_finite(xPc_NaN)
        @test datarow_valid_NaN[:,1] == [true, false, false]
        @test all(datarow_valid_NaN[:,2:end])
    end
    #    
    # include("test/test_scratch.jl")
    # g = PBMPopulationApplicator(f_pop!, n_MC; θP, θI, θFix, xPvec) # need to recreate to have effect?
    datarow_valid_NaN = CP.is_xP_finite(xPc_NaN[:,1])
    pred_NaN = copy(HVI.apply_model!(randn!(pred), g_fin, θP, θsI, xPc_NaN[:,1], datarow_valid_NaN[:,1]))
    @test pred_NaN[1,:] ≈ pred1[1,:]
    @test pred_NaN[2:3,:] ≈ zero(pred_NaN[2:3,:])
    xP_before = copy(xPc_NaN[:,1]); xP_arg = xPc_NaN[:,1]; datarow_valid_arg = datarow_valid_NaN[:,1]
    DI.gradient(fsum, di_backend_fd, θPM, DI.Constant(g), DI.Constant(xP_arg), DI.Constant(datarow_valid_arg))
    isequal(xP_arg, xP_before)
    #
    # now with PBM that does not take care of NaN
    #   but handled in fsum_finite
    apply_model!(randn!(pred), g, θsP, θsI, xPc_NaN[:,1], datarow_valid[:,1])
    @test all(isfinite, pred[1,:])
    @test all(!(isfinite), pred[2:end,:])
    cost = fsum_finite(θPM, g, xPc_NaN[:,1], datarow_valid[:,1])
    @test isfinite(cost)
    @test cost == sum(pred[1,:])
    gr_NaN = DI.gradient(fsum_finite, di_backend_fd, θPM, DI.Constant(g), DI.Constant(xPc_NaN[:,1]), DI.Constant(datarow_valid_NaN[:,1]))
    @test all(isfinite, gr_NaN.θsP)
    @test all(isfinite, gr_NaN.θsI)
    # masked rows must not contribute: compare to gradient of only the valid first row
    gr_row1 = DI.gradient((θPM, g, xPvec, datarow_valid) -> sum(HVI.apply_model(g, θPM.θsP, θPM.θsI, xPvec, datarow_valid)[1,:]), 
        di_backend_fd, θPM, DI.Constant(g), DI.Constant(xPc[:,1]), DI.Constant(datarow_valid_NaN[:,1]))
    @test gr_NaN.θsP ≈ gr_row1.θsP
    @test gr_NaN.θsI ≈ gr_row1.θsI
    () -> begin
        gr_NaN_rt = DI.gradient(fsum, di_backend_rt, θPM, DI.Constant(g), DI.Constant(xPc_NaN[:,1]), DI.Constant(datarow_valid_NaN[:,1]))
        @test gr_NaN_rt.θsP ≈ gr_NaN.θsP
        @test gr_NaN_rt.θsI ≈ gr_NaN.θsI
    end
end;

