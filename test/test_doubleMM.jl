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
    # (; xM, θP_true, θIs_true, xP,  y_true,  y_o, y_unc,
    # ) = gen_hybridproblem_synthetic(rng, prob; scenario=scenario_local);
    # @test eltype(xM) == eltype(θP_true) == eltype(θIs_true) == Float32
    # n_sites_cluster, clusters = CP.get_clusters(n_indiv_train; scenario=scenario_local)
    # θI_cl_center = map(x -> CA.getdata(par_templates.θI) .* x, [0.8, 1.0, 1.2])
    # #(; transP, transI) = get_hybridproblem_transforms(prob; scenario)
    # #ζI_cl_center = Ref(inverse(transI)(CA.getdata(par_templates.θI))) .* [0.8, 1.0, 1.2] # cluster centers
    # # i = 1 # i = 2 # i = 3
    # for i in 1:length(n_sites_cluster)
    #     #@show i
    #     local i_sites_i = findall(clusters .== i)
    #     @test all(isapprox.(
    #         vec(mean(CA.getdata(θIs_true[:,i_sites_i]); dims = 2)), θI_cl_center[i], rtol = 0.05))
    #     @test all(isapprox.(vec(std(CA.getdata(θIs_true[:,i_sites_i]); dims = 2)) ./ θI_cl_center[i],
    #         0.05, rtol = 0.5))
    # end
    # @test size(xP) == (16, n_indiv_train)
    # @test size(y_o) == (8, n_indiv_train)
    # # test same results for same rng
    # rng2 = StableRNG(111)
    # gen2 = gen_hybridproblem_synthetic(rng2, prob; scenario=scenario_local)
    # @test gen2.y_o == y_o
    # # @usingany UnicodePlots
    # # histogram(θIs_true[1,:], nbins = 30)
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
    transIs = StackedArray(get_hybridproblem_transforms(prob; scenario).transI, n_indiv_train)
    ζIs_true = inverse(transIs)(θIs_true)
    flossg = (ϕg) -> begin
        ζIs = g(xM, ϕg) # predict the parameters on unconstrained space
        # θIs_tr = transIs(ζIs)
        # loss = sum(abs2, θIs_tr' .- θIs_true)
        loss = sum(abs2, ζIs .- ζIs_true)
        return loss
    end
    optf = Optimization.OptimizationFunction((ϕg, p) -> flossg(ϕg), Optimization.AutoZygote())
    optprob = Optimization.OptimizationProblem(optf, ϕg0)
    tmp = solve(optprob, Adam(0.02), maxiters = 1600)
    ϕg = tmp.u
    ζIs = g(xM, ϕg) # predict the parameters on unconstrained space
    # @usingany UnicodePlots
    scatterplot(vec(ζIs_true[1,:]), vec(ζIs[1,:]))
    scatterplot(vec(ζIs_true[2,:]), vec(ζIs[2,:]))
    i = 3
    i_sites_i = findall(clusters .== i)
    scatterplot(vec(ζIs_true[1,i_sites_i]), vec(ζIs[1,i_sites_i]))
    scatterplot(vec(ζIs_true[2,i_sites_i]), vec(ζIs[2,i_sites_i]))
    #
    θIs_tr = transIs(ζIs')
    scatterplot(vec(θIs_true[1,:]), vec(θIs_tr'[1,:]))
    scatterplot(vec(θIs_true[2,:]), vec(θIs_tr'[2,:]))
end

rng = StableRNG(111) # make sure to be the same as when constructing train_dataloader
(; xM, θP_true, θIs_true, xP,  y_true,  y_o, y_unc,
) = gen_hybridproblem_synthetic(rng, prob; scenario);
i_sites = 1:n_indiv_train
fneglogden = get_hybridproblem_neg_logden_obs(prob; scenario)

@testset "get_hybridproblem_n_batchmax" begin
    dl = get_hybridproblem_train_dataloader(prob; scenario)
    n_batch = get_hybridproblem_n_batchmax(prob; scenario)
    @test n_batch == size(first(dl)[1],2)
end

@testset "gen_hybridproblem_synthetic" begin
    @test eltype(xM) == eltype(θP_true) == eltype(θIs_true) == Float32
    @test isapprox(
        vec(mean(CA.getdata(θIs_true); dims = 2)), CA.getdata(par_templates.θI), rtol = 0.02)
    @test isapprox(vec(std(CA.getdata(θIs_true); dims = 2)),
        CA.getdata(par_templates.θI) .* 0.1, rtol = 0.1)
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
#     θvec = CA.ComponentVector(P = θP_true, Ms = θIs_true)
#     #xPM = map(xP1s -> repeat(xP1s', n_indiv_train), xP[1])
#     #xPM = (S1 = CA.getdata(xP[:S1, :])', S2 = CA.getdata(xP[:S2, :])')
#     xPM = xP
#     #θ = hcat(θP_true[is], θIs_true')
#     intθ1 = get_concrete(ComponentArrayInterpreter(vcat(θP_true, θIs_true[:, 1])))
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
#         θP = θP_true, θI = θIs_true[:,1], θFix=CA.ComponentVector(), xPvec=xP[:,1])
#     (y_exp, _addq_exp) = f_batch(θP_true, θIs_true', xP)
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
    θsI = θIs_true[:,1] .* ones(FT, n_MC)'
    θvec = CA.ComponentVector(; θsP, θsI)
    θFix = CA.ComponentVector{FT}()
    θsFix = copy(reshape(θFix, :, n_MC))
    θsFix_dc = PAT.DiffCache(θsFix, chunksize)
    xPi = xP[:,i_indiv] #(S1 = CA.getdata(xP[:S1, :])', S2 = CA.getdata(xP[:S2, :])')
    axθ = (CA.getaxes(θP_true)[1], CA.getaxes(θIs_true)[1], CA.getaxes(θFix)[1])
    #θ = hcat(θP_true[is], θIs_true')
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
            θs = CP.VcatCAs(axθ, CA.getdata(θvec.θsP), CA.getdata(θvec.θsI), CA.getdata(θFixm_dual))    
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
