using Test
using HybridVariationalInference
using HybridVariationalInference: HybridVariationalInference as CP
using HybridVariationalInference: HybridVariationalInference as HVI
using StableRNGs
using Random
using Statistics
using ComponentArrays: ComponentArrays as CA
using StaticArrays: StaticArrays as SA
using Bijectors
import PreallocationTools as PAT

#using SimpleChains
using Lux
using MLUtils
#import Zygote
import Enzyme
import DifferentiationInterface as DI
backend = DI.AutoEnzyme()
import ForwardDiff
chunksize = 8 # same chunk for AD backend and DiffCache of applicator, avoids resizing
di_backend_fd = DI.AutoForwardDiff(; chunksize)


import Optimization
using OptimizationOptimisers
using MLDataDevices

# using CUDA: CUDA
# using GPUArraysCore

using Suppressor

gdev = gpu_device()
cdev = cpu_device()

prob = DoubleMM.DoubleMMCase()
scenario = Val((:default,:usePopPBM,:useLux))


#using Flux
#scenario = Val((:use_Flux,))
#scenario = Val((:use_Flux,:f_on_gpu))

n_indiv_train = get_hybridproblem_n_indiv_train(prob; scenario)
par_templates = get_hybridproblem_par_templates(prob; scenario)

@testset "get_hybridproblem_priors" begin
    θall = vcat(par_templates...)
    priors = get_hybridproblem_priors(prob; scenario)
    @test mode(priors[:K2]) == θall.K2
    @test quantile(priors[:K2], 0.95) ≈ θall.K2 * 3 # fitted in f_doubleMM
end

@testset "gen_hybridproblem_synthetic clustered_sites" begin
    # local scenaior_local
    # scenario_local = Val((HVI._val_value(scenario)..., :clustered_sites,:exactML))
    # scenario_local = Val((HVI._val_value(scenario)..., :clustered_sites))
    # par_templates = get_hybridproblem_par_templates(prob; scenario=scenario_local)
    # rng = StableRNG(111) # make sure to be the same as when constructing train_dataloader
    # (; xM, θP_true, θMs_true, xP,  y_true,  y_o, y_unc,
    # ) = gen_hybridproblem_synthetic(rng, prob; scenario=scenario_local);
    # @test eltype(xM) == eltype(θP_true) == eltype(θMs_true) == Float32
    # n_sites_cluster, clusters = CP.get_clusters(n_indiv_train; scenario=scenario_local)
    # θM_cl_center = map(x -> CA.getdata(par_templates.θM) .* x, [0.8, 1.0, 1.2])
    # #(; transP, transM) = get_hybridproblem_transforms(prob; scenario)
    # #ζM_cl_center = Ref(inverse(transM)(CA.getdata(par_templates.θM))) .* [0.8, 1.0, 1.2] # cluster centers
    # # i = 1 # i = 2 # i = 3
    # for i in 1:length(n_sites_cluster)
    #     #@show i
    #     local i_sites_i = findall(clusters .== i)
    #     @test all(isapprox.(
    #         vec(mean(CA.getdata(θMs_true[:,i_sites_i]); dims = 2)), θM_cl_center[i], rtol = 0.05))
    #     @test all(isapprox.(vec(std(CA.getdata(θMs_true[:,i_sites_i]); dims = 2)) ./ θM_cl_center[i],
    #         0.05, rtol = 0.5))
    # end
    # @test size(xP) == (16, n_indiv_train)
    # @test size(y_o) == (8, n_indiv_train)
    # # test same results for same rng
    # rng2 = StableRNG(111)
    # gen2 = gen_hybridproblem_synthetic(rng2, prob; scenario=scenario_local)
    # @test gen2.y_o == y_o
    # # @usingany UnicodePlots
    # # histogram(θMs_true[1,:], nbins = 30)
    # # histogram(xM[1,:], nbins = 30)
    # # histogram(y_o[1,:], nbins = 30) 
    # # histogram(y_o[4,:], nbins = 30)   # only vague pattern of clustering in obs
    # # histogram(y_o[8,:], nbins = 30)
end

() -> begin
    # fit a neural network to predict the parameters of the clusters from the covariates
    # and test, if covariates hold enough information to predict the parameters
    g, ϕg0 = get_hybridproblem_MLapplicator(prob; scenario)
    ϕg = ϕg0
    transMs = StackedArray(get_hybridproblem_transforms(prob; scenario).transM, n_indiv_train)
    ζMs_true = inverse(transMs)(θMs_true)
    flossg = (ϕg) -> begin
        ζMs = g(xM, ϕg) # predict the parameters on unconstrained space
        # θMs_tr = transMs(ζMs)
        # loss = sum(abs2, θMs_tr' .- θMs_true)
        loss = sum(abs2, ζMs .- ζMs_true)
        return loss
    end
    optf = Optimization.OptimizationFunction((ϕg, p) -> flossg(ϕg), Optimization.AutoZygote())
    optprob = Optimization.OptimizationProblem(optf, ϕg0)
    tmp = solve(optprob, Adam(0.02), maxiters = 1600)
    ϕg = tmp.u
    ζMs = g(xM, ϕg) # predict the parameters on unconstrained space
    # @usingany UnicodePlots
    scatterplot(vec(ζMs_true[1,:]), vec(ζMs[1,:]))
    scatterplot(vec(ζMs_true[2,:]), vec(ζMs[2,:]))
    i = 3
    i_sites_i = findall(clusters .== i)
    scatterplot(vec(ζMs_true[1,i_sites_i]), vec(ζMs[1,i_sites_i]))
    scatterplot(vec(ζMs_true[2,i_sites_i]), vec(ζMs[2,i_sites_i]))
    #
    θMs_tr = transMs(ζMs')
    scatterplot(vec(θMs_true[1,:]), vec(θMs_tr'[1,:]))
    scatterplot(vec(θMs_true[2,:]), vec(θMs_tr'[2,:]))
end

rng = StableRNG(111) # make sure to be the same as when constructing train_dataloader
(; xM, θP_true, θMs_true, xP,  y_true,  y_o, y_unc,
) = gen_hybridproblem_synthetic(rng, prob; scenario);
i_sites = 1:n_indiv_train
fneglogden = get_hybridproblem_neg_logden_obs(prob; scenario)

@testset "get_hybridproblem_n_batchmax" begin
    dl = get_hybridproblem_train_dataloader(prob; scenario)
    n_batch = get_hybridproblem_n_batchmax(prob; scenario)
    @test n_batch == size(first(dl)[1],2)
end

@testset "gen_hybridproblem_synthetic" begin
    @test eltype(xM) == eltype(θP_true) == eltype(θMs_true) == Float32
    @test isapprox(
        vec(mean(CA.getdata(θMs_true); dims = 2)), CA.getdata(par_templates.θM), rtol = 0.02)
    @test isapprox(vec(std(CA.getdata(θMs_true); dims = 2)),
        CA.getdata(par_templates.θM) .* 0.1, rtol = 0.1)
    test_data = get_hybridproblem_test_data(prob; scenario)
    n_indiv_test = size(test_data.xP,2)
    @test size(xP) == (16, n_indiv_train + n_indiv_test)
    @test size(y_o) == (8, n_indiv_train + n_indiv_test)

    # test same results for same rng
    rng2 = StableRNG(111)
    gen2 = gen_hybridproblem_synthetic(rng2, prob; scenario)
    @test gen2.y_o == y_o
end

# tests PBMSiteApplicator, to remove
# @testset "f_doubleMM_Matrix" begin
#     is = repeat((1:length(θP_true))', n_indiv_train)
#     θvec = CA.ComponentVector(P = θP_true, Ms = θMs_true)
#     #xPM = map(xP1s -> repeat(xP1s', n_indiv_train), xP[1])
#     #xPM = (S1 = CA.getdata(xP[:S1, :])', S2 = CA.getdata(xP[:S2, :])')
#     xPM = xP
#     #θ = hcat(θP_true[is], θMs_true')
#     intθ1 = get_concrete(ComponentArrayInterpreter(vcat(θP_true, θMs_true[:, 1])))
#     #θpos = get_positions(intθ1)
#     intθ = get_concrete(ComponentArrayInterpreter((n_indiv_train,), intθ1))
#     # TODO replace is by ComponentArrayInterpreter
#     fy = let is = is, intθ = intθ
#         (θvec, xPM) -> begin
#             θ = hcat(CA.getdata(θvec.P[is]), CA.getdata(θvec.Ms'))
#             θc = intθ(θ)
#             y = CP.DoubleMM.f_doubleMM_sites(θc, xPM)
#             #y = @inferred CP.DoubleMM.f_doubleMM(θ, xPM, intθ)
#             # @descend_code_warntype CP.DoubleMM.f_doubleMM(θ, xPM, intθ)
#             #y = CP.DoubleMM.f_doubleMM(θ, xPM, θpos)
#         end
#     end
#     (y, _addq) = @inferred fy(θvec, xPM)

#     f_batch = PBMSiteApplicator(CP.DoubleMM.f_doubleMM; 
#         θP = θP_true, θM = θMs_true[:,1], θFix=CA.ComponentVector(), xPvec=xP[:,1])
#     (y_exp, _addq_exp) = f_batch(θP_true, θMs_true', xP)
#     @test y == y_exp
#     fy(θvec, xPM)
#     ygrad = DI.gradient(θv -> sum(fy(θv, xPM)[1]), backend, θvec)[1]
#     if gdev isa MLDataDevices.AbstractGPUDevice
#         # θg = gdev(θ)
#         # xPMg = gdev(xPM)
#         # yg = CP.DoubleMM.f_doubleMM(θg, xPMg, intθ);
#         θvecg = gdev(θvec); # errors without ";"
#         xPMg = CP.apply_preserve_axes(gdev, xPM); 
#         #yg, _addg = fy(θvecg, xPMg)
#         yg, -addg = @inferred fy(θvecg, xPMg);
#         #@usingany Cthulhu
#         #@descend_code_warntype fy(θvecg, xPMg)
#         @test cdev(yg) == y_exp
#         ygradg = DI.gradient(θv -> sum(fy(θv, xPMg)[1]), backend, θvecg)[1];
#         @test ygradg isa CA.ComponentArray
#         @test CA.getdata(ygradg) isa GPUArraysCore.AbstractGPUArray
#         ygradgc = CP.apply_preserve_axes(cdev, ygradg) # can print the cpu version
#         # ygradgc.P .- ygrad.P
#         # ygradgc.Ms
#     end
# end

@testset "neg_logden_obs" begin
    i_indiv = 1
    n_MC = 4
    FT = eltype(θP_true)
    θsP = θP_true .* ones(FT, n_MC)'
    θsM = θMs_true[:,1] .* ones(FT, n_MC)'
    θvec = CA.ComponentVector(; θsP, θsM)
    θFix = CA.ComponentVector{FT}()
    θsFix = copy(reshape(θFix, :, n_MC))
    θsFix_dc = PAT.DiffCache(θsFix, chunksize)
    xPi = xP[:,i_indiv] #(S1 = CA.getdata(xP[:S1, :])', S2 = CA.getdata(xP[:S2, :])')
    axθ = (CA.getaxes(θP_true)[1], CA.getaxes(θMs_true)[1], CA.getaxes(θFix)[1])
    #θ = hcat(θP_true[is], θMs_true')
    n_obs = CP.get_n_obs(xPi)
    pred = Matrix{FT}(undef, n_obs, n_MC)
    pred_dc = PAT.DiffCache(pred, chunksize)
    y_oi = y_o[:,i_indiv]
    y_unci = y_unc[:,i_indiv]
    datarow_validi = is_xP_finite(xPi)
    fcost = let θsFix = θsFix, θsFix_dc = θsFix_dc, pred=pred, pred_dc = pred_dc
        (θvec, xPi, y_oi, y_unci, datarow_validi) -> begin
            θFixm_dual = eltype(θvec) <: ForwardDiff.Dual ? PAT.get_tmp(θsFix_dc, θvec) : θsFix
            pred_dual = eltype(θvec) <: ForwardDiff.Dual ? PAT.get_tmp(pred_dc, θvec) : pred
            θs = CP.VcatCAs(axθ, CA.getdata(θvec.θsP), CA.getdata(θvec.θsM), CA.getdata(θFixm_dual))    
            CP.DoubleMM.f_doubleMM!(pred_dual, θs, xPi, datarow_validi)
            res = sum((pred_dual .- y_oi)./y_unci) # sum across parameters and MC columns
            res
        end
    end
    #fcost = CP.tmp_fcost(is, intθ, fneglogden)
    cost = @inferred fcost(θvec, xPi, y_oi, y_unci, datarow_validi)
    # @descend_code_warntype fcost(θvec, xPM, y_o, y_unc)
    #ygrad = DI.gradient(θv -> fcost(θv, xPM, y_o, y_unc), backend, θvec)
    ygrad = DI.gradient(fcost, di_backend_fd, θvec, DI.Constant(xPi), DI.Constant(y_oi), DI.Constant(y_unci), DI.Constant(datarow_validi))
    @test ygrad isa CA.ComponentArray
    if gdev isa MLDataDevices.AbstractGPUDevice
        # θg = gdev(θ)
        # xPMg = gdev(xPM)
        # yg = CP.DoubleMM.f_doubleMM(θg, xPMg, intθ);
        θvecg = gdev(θvec);
        xPMg = gdev(xPM);
        y_og = gdev(y_o);
        y_uncg = gdev(y_unc);
        costg = fcost(θvecg, xPMg, y_og, y_uncg)
        @test costg ≈ cost
        ygradg = Zygote.gradient(θv -> fcost(θv, xPMg, y_og, y_uncg), θvecg)[1]; # errors without ";"
        @test ygradg isa CA.ComponentArray
        @test CA.getdata(ygradg) isa GPUArraysCore.AbstractGPUArray
        ygradgc = CP.apply_preserve_axes(cdev, ygradg) # can print the cpu version
        # ygradgc.P .- ygrad.P
        # ygradgc.Ms
    end
end

if gdev isa MLDataDevices.AbstractGPUDevice
    @warn "skipping GPU test in test_doubleMM"
    # scenario = Val((:use_Flux,:use_gpu))
    # g, ϕg0 = get_hybridproblem_MLapplicator(rng, prob; scenario)
    # ϕg0_gpu = gdev(ϕg0)
    # xM_gpu = gdev(xM)
    # g_gpu = gdev(g)

    # @testset "transfer NormalScalingModelApplicator to gpu" begin
    #     @test g_gpu.μ isa GPUArraysCore.AbstractGPUArray
    #     y_gpu = g_gpu(xM_gpu, ϕg0_gpu)
    #     @test y_gpu isa GPUArraysCore.AbstractGPUArray
    #     y = g(xM, ϕg0)
    #     @test cdev(y_gpu) ≈ y
    # end
end
