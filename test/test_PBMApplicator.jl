using Test
using HybridVariationalInference
import HybridVariationalInference as HVI
import HybridVariationalInference as CP
using ComponentArrays: ComponentArrays as CA
import Random: randn!

#import Zygote
import DifferentiationInterface as DI
import Enzyme
di_backend = DI.AutoEnzyme(; function_annotation=Enzyme.Duplicated)
di_backend_rt = DI.AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse), function_annotation=Enzyme.Duplicated)

using MLDataDevices
#import CUDA, cuDNN, GPUArraysCore

f_pop! = function(pred, θs, xPc::CA.ComponentVector{T}) where T
    S1 = xPc[Val(:s1)]
    # multiply NaN driver rows by zero - do the same in cost functions for observations
    is_valid = isfinite.(CA.getdata(S1)) 
    @row_valviews a1, a2, b, c = θs
    # convert parameters to row vectors, so both parameters and drivers are recyled to matrix 
    pred .=  is_valid .* (a1' .+  log.(a2') .* abs2.(cos.(b' .- 0.2)) .* S1.^2)
    pred
end

() -> begin
    include("test/test_scratch.jl")
end

@testset "PBMPopulationApplicator" begin
    n_obs = 3
    n_site = 5
    n_MC = 4
    xPvec = CA.ComponentVector(s1 = 1.0:n_obs)
    xPc = xPvec .* ones(n_site)' .+ abs2.(randn(n_obs, n_site) .* 0.1)
    θP = CA.ComponentVector(b=3.0)
    θM = CA.ComponentVector(a1=2.0,a2=1.0)
    θFix  = CA.ComponentVector(c=1.5)
    #
    θsM = (θM .* ones(n_MC)') .+ abs2.(randn(length(θM), n_MC) .* 0.1)
    axθ = (CA.getaxes(θP)[1], CA.getaxes(θM)[1], CA.getaxes(θFix)[1])
    θsP = (θP .* ones(n_MC)')
    θsFix = (θFix .* ones(n_MC)')
    θc = CP.VcatCAs(axθ, CA.getdata(θsP), CA.getdata(θsM), CA.getdata(θsFix))    
    pred = Matrix{Float64}(undef, n_obs, n_MC)
    pred1 = copy(f_pop!(pred, θc, xPc[:,1]))
    g = PBMPopulationApplicator(f_pop!, n_MC; θP, θM, θFix, xPvec)
    # single site (xP Vector), several MC (P and Ms Matrix)
    HVI.apply_model!(randn!(pred), g, θsP, θsM, xPc[:,1])
    @test pred ≈ pred1
    # given only single θP
    HVI.apply_model!(randn!(pred), g, θP, θsM, xPc[:,1])
    @test pred ≈ pred1

    function sum_apply(g, θsP, θsM, xPvec) 
        n_MC = size(θsM, 2)
        n_obs = CP.get_n_obs(xPvec)
        pred = zeros(eltype(θsM), n_obs, n_MC)
        sum(HVI.apply_model!(pred, g, θsP, θsM, xPvec))
    end
    sum_apply(g, θsP, θsM, xPc[:,1])

    # TODO use  θFixm into a buffer owned by app (as the DiffCache path 
    grPs = DI.gradient((nt, g, xPvec) -> sum_apply(g, nt.θsP, nt.θsM, xPvec), di_backend_rt, (;θsP, θsM), DI.Constant(g), DI.Constant(xPc[:,1]))
    #grPs = DI.gradient((nt, g, xPvec) -> sum_apply(g, nt.θsP, nt.θsM, xPvec), di_backend, (;θsP, θsM), DI.Constant(g), DI.Constant(xPc[:,1]))

    # TODO test NaN handling
    xPc_NaN = copy(xPc); xPc_NaN[2:3,1] .= NaN
    # include("test/test_scratch.jl")
    # g = PBMPopulationApplicator(f_pop!, n_MC; θP, θM, θFix, xPvec) # need to recreate to have effect?
    pred_NaN = copy(HVI.apply_model!(randn!(pred), g, θP, θsM, xPc_NaN[:,1]))
    @test pred_NaN[1,:] ≈ pred1[1,:]
    @test pred_NaN[2:3,:] ≈ zero(pred_NaN[2:3,:])

    gr_NaN = DI.gradient((nt, g, xPvec) -> sum_apply(g, nt.θsP, nt.θsM, xPvec), di_backend_rt, (;θsP, θsM), DI.Constant(g), DI.Constant(xPc_NaN[:,1]))
    # broken @test all(isfinite.(gr_NaN[1])) 
end;

