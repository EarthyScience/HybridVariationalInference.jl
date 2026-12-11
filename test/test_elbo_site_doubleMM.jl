ENV["MLDATADEVICES_SILENCE_WARN_NO_GPU"]="1" # suppress warning on missing CUDA
#using LinearAlgebra, BlockDiagonals
using LinearAlgebra
using StatsFuns: logistic

using Test
using HybridVariationalInference
using HybridVariationalInference: HybridVariationalInference as CP
using HybridVariationalInference: HybridVariationalInference as HVI
using StableRNGs
using Random
using ComponentArrays: ComponentArrays as CA
#using TransformVariables
using Bijectors
#import PreallocationTools as PAT
import JLD2
import PDMats
import StaticArrays as SA

import Lux
# import Enzyme
import ForwardDiff
import Optimisers
using CommonSolve

import MLUtils
import PreallocationTools as PAT



prob0 = DoubleMM.DoubleMMCase()
#scenario = Val((:use_Lux,:usePopPBM,:covarK2,:uniscaling,))
#scenario = Val((:use_Lux,:usePopPBM,:uniscaling,)) # omit covars -> vector site ϕm
#scenario = Val((:use_Lux,:usePopPBM,:uniscaling,:use_rangescaling)) # omit covars, rangescaling
#scenario = Val((:use_Lux,:useSitePBM,:uniscaling,:use_rangescaling)) # omit covars, rangescaling
#scenario = Val((:use_Lux,:usePopPBM,:use_rangescaling)) 
#scenario = Val((:use_Lux,:usePopPBM,:use_rangescaling,:omit_r0)) # MCMC also goes away from truth including r0
scenario_base = Val((:use_Lux,:usePopPBM,:use_rangescaling,:omit_r0,:covarK2)) 
scenario = scenario_base
scen = CP._val_value(scenario)

#-------------------------------------------------------------
@testset "grad_neg_elbo_sites" begin
    diffchunk = ForwardDiff.Chunk(8)
    n_MC = 3; n_MC_val = Val(3)
    rng = StableRNG(1234)
    n_indiv_train  = get_hybridproblem_n_indiv_train(prob0; scenario)
    (; xM, θP_true, θMs_true, xP,  y_true,  y_o, y_unc,) = gen_hybridproblem_synthetic(rng, prob0; scenario);
    n_batchmax = get_hybridproblem_n_batchmax(prob0; scenario)
    i_indiv_batch = 10 .+ (1:n_batchmax)

    (;ϕqP, ϕqI) = CP.get_hybridproblem_initial_ϕc(prob0; scenario)
    g, ϕg = get_hybridproblem_MLapplicator(prob0; scenario)
    ϕc = (; ϕg=CA.getdata(ϕg), ϕqP=ϕqP, ϕqI=ϕqI)

    indiv_args1 = (;xM = CA.getdata(xM)[:,i_indiv_batch], xP = CA.getdata(xP)[:,i_indiv_batch], 
        y_o = CA.getdata(y_o)[:,i_indiv_batch], y_unc = CA.getdata(y_unc)[:,i_indiv_batch], 
        datarow_valid = CP.is_xP_finite(xP)[:,i_indiv_batch], i_indiv_train = i_indiv_batch) 
    #
    pbm_spec = get_hybridproblem_PBModelSpec(prob0; scenario)
    pbm = get_PBModelApplicator(pbm_spec, ϕc.ϕqP, n_MC_val, diffchunk)      
    nljoint_args_fix =(;
         f! = pbm, 
         fLogLik! = get_hybridproblem_neg_logden_obs(prob0; scenario),
         )
    # for point estimate construct a PBM applicator with n_MC_va = Val(1)
    # TODO PBModelApplicator for different nMC
    # TODO replace pbm in fitting function 
    pbm1 = @inferred get_PBModelApplicator(pbm; n_MC_val = Val(1))  # changing the model applicator
    @test size(pbm1.θFixm,2) == 1
    nljoint_args_fix1 =(;nljoint_args_fix..., f! = pbm1)
    h0 = prepare_elbo_helpers(prob0; scenario, ϕc, y_o = indiv_args1.y_o, n_MC);
    h0_point = prepare_elbo_helpers(prob0; scenario, ϕc, y_o = indiv_args1.y_o, n_MC=1);
    approx_spec = get_hybridproblem_HVIApproxSpec(prob0; scenario)
    approx = get_HVIApproximation(approx_spec, ϕc)

    randn!(h0.θsP) # for testing should initialized to finite values
    randn!(h0_point.θsP) # for testing should initialized to finite values
    par_templates = get_hybridproblem_par_templates(prob0; scenario)
    @assert n_batchmax >= length(i_indiv_batch)
    n_θP = length(par_templates.θP)
    n_θM = length(par_templates.θM)
    rnormPM = CP.prepare_rnorm(ϕc.ϕqP; n_θP, n_θM, n_MC, n_indiv = n_batchmax)
    rnormPM_point = CP.prepare_rnorm(ϕc.ϕqP; n_θP, n_θM, n_MC=1, n_indiv = n_batchmax)

    local  rng1, ϕ, sample_args, primal
    ϕ = map(CA.getdata, ϕc)
    rng1 = StableRNG(1234)
    CP.randnPM!(rng1, rnormPM)
    randn!(rng1, ϕ.ϕg)
    randn!(rng1, xM)
    indiv_args = indiv_args1
    pbm_covars = get_hybridproblem_pbmpar_covars(prob0; scenario)
    pbm_covar_indices = CP.pbm_covar_indices_from(pbm_covars, keys(par_templates.θP))        
    intϕqP = get_concrete(ComponentArrayInterpreter(ϕqP))
    intϕqI = get_concrete(ComponentArrayInterpreter(ϕqI))
    cor_ends = get_hybridproblem_cor_ends(prob0; scenario)
    (; transP, transM) = get_hybridproblem_transforms(prob0; scenario)
    sample_args = (;
        approx, g, is_testmode = true, pbm_covar_indices, intϕqP, intϕqI, cor_ends, 
        transP, transM, n_indiv_train)
    primal = CP.neg_elbo_sites!(h0, CP.NegElbo(), ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix)
    function loop_neg_elbo_sites!(n, h0, ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix)
        for _ in 1:n
            @noinline CP.neg_elbo_sites!(h0, CP.NegElbo(), ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix)
        end
        nothing
    end
    #@profview_allocs loop_neg_elbo_sites!(100_000, h0, ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix)
    function alloc_neg_elbo_sites!(h0, ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix)
        @allocated loop_neg_elbo_sites!(10, h0, ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix)
    end
    # allocations come from Lux StatefulLuxLayer
    alloc_neg_elbo_sites!(h0, ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix)
    @test alloc_neg_elbo_sites!(h0, ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix) <= 128_000
    #
    local sample_args_rev, res0, gradh0
    sample_args_rev = (; sample_args..., is_testmode=false)
    #
    res0, gradh0 = @inferred CP.grad_neg_elbo_sites(
        h0, (;), CP.NegElbo(), ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix; n_MC_val,
        #n_workers = 3,
        );
    res0_point, gradh0_point = @inferred CP.grad_neg_elbo_sites(
        h0_point, (;), CP.NegLogDensity(), ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix1; n_MC_val,
        #n_workers = 3,
        )
    function loop_grad_neg_elbo_sites(
        n, h0, gradh0, loss_mode, ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix; n_MC_val)
        for _ in 1:n
            @noinline CP.grad_neg_elbo_sites(
                h0, gradh0, loss_mode, ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix; n_MC_val)
        end
        nothing
    end
    function alloc_grad_neg_elbo_sites(h0, gradh0, loss_mode, ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix; n_MC_val)
        # avoid global variables -> pass them through function
        loop_grad_neg_elbo_sites(1, h0, gradh0, loss_mode, ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix; n_MC_val)
        GC.gc()        
        #@profview_allocs loop_grad_neg_elbo_sites(10_000,h0, gradh0, loss_mode, ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix; n_MC_val)
        #@profview loop_grad_neg_elbo_sites(10_000,h0, gradh0, loss_mode, ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix; n_MC_val)
        #@test (@allocated loop_grad_neg_elbo_sites(100,h0, gradh0, loss_mode, ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix; n_MC_val)) <= 6_748_800
        # TODO inspect why more allocations when calling from runtests or command line
        local alloc
        alloc = @allocated loop_grad_neg_elbo_sites(100,h0, gradh0, loss_mode, ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix; n_MC_val)
        @test alloc <= 6_753_536  #6_748_800 #
        alloc
    end
    alloc_grad_neg_elbo_sites(h0, gradh0, CP.NegElbo(), ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix; n_MC_val)
    alloc_grad_neg_elbo_sites(h0_point, gradh0_point, CP.NegLogDensity(), ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix1; n_MC_val)
end

@testset "grad_neg_elbo_sites_enzyme" begin
    # local ϕqIc, ϕqPc, rng1, indiv_args, ϕ, sample_args, primal
    # ϕqIc = intϕqI(ϕqI)
    # ϕqPc = intϕqP(ϕqP)
    # #
    # rng1 = StableRNG(1234)
    # CP.randnPM!(rng1, rnormPM)
    # randn!(rng1, ϕgv)
    # randn!(rng1, xM)
    # indiv_args = indiv_args1
    # ϕ = (;ϕg=ϕgv, ϕqP, ϕqI)
    # sample_args = (;
    #     approx, g, is_testmode = true, pbm_covar_indices, intϕqP, intϕqI, cor_ends, 
    #     transP, transM)
    # primal = CP.neg_elbo_sites!(h0_point, CP.NegLogDensity(), ϕ, rnormPM_point, sample_args, indiv_args, nljoint_args_fix)
    # dϕ, _ = CP.grad_neg_elbo_sites_enzyme(
    #     h0_point, (;), CP.NegLogDensity(), ϕ, rnormPM_point, sample_args, indiv_args, nljoint_args_fix,
    #     )
    # dϕ.ϕqP
end

function test_scen(sceanrio::Val{scen}; call_only = false) where scen
    # call_only = false
    # in order to test inversion, set the dataloader to the synthetic data
    rng1 = rng = StableRNG(111)
    local xM, xP, y_o, y_unc, θP_true, θMs_true, y_true
    (; xM, xP, y_o, y_unc, θP_true, θMs_true, y_true) = HVI.gen_hybridproblem_synthetic(rng1, prob0; scenario)
    # constrain to training dataset
    n_indiv_all = size(y_o,2)
    i_indiv_test = HVI.get_i_sites_test(prob0; scenario)
    i_indiv = setdiff(1:n_indiv_all, i_indiv_test)
    n_indiv_train = length(i_indiv)
    (; xM, xP, y_o, y_unc, θMs_true, y_true) = map(
        (; xM, xP, y_o, y_unc, θMs_true, y_true)) do x
        x[:,i_indiv]
    end
    prob = HybridProblem(prob0; scenario) # test transferring all components
    # prob = prob0  # for faster debugging of f_doubleMM functions
    y_o2 = get_hybridproblem_train_dataloader(prob; scenario).data[3]
    @test y_o == y_o2 # make sure to use the same synthetic data for good y_true
    solver = HybridSolverSite(alg=Optimisers.Adam(0.02))
    #ϕ0c = (;ϕg = copy(CA.getdata(ϕg)), ϕqP=copy(ϕqP), ϕqI=copy(ϕqI))
    # res = CommonSolve.solve(prob_syn, solver, CP.NegLogDensity(), (;); scenario, 
    #     epochs=0,  );
    # ϕ0c = res.ϕc
    ϕ0c = get_hybridproblem_initial_ϕc(prob; scenario)
    ϕ0c.ϕqP.μζP .+= log(0.8)  # start from 90%
    exp.(ϕ0c.ϕqP.μζP) # updated during solve
    # @usingany Cthulhu
    # first point estimate
    rng = StableRNG(1234)
    res = CommonSolve.solve(rng, prob, solver, CP.NegLogDensity(); ϕ0c, scenario, 
        epochs=call_only ? 1 : 6_000,
        #show_train_loss = Val(true)
        patience = call_only ? 1 : 50,
        );
    @inferred first(CommonSolve.solve(rng, prob, solver, CP.NegLogDensity(); ϕ0c= res.ϕc, scenario, 
        epochs=1,
        ))
    # need more iterations to reach correct θsP
    # res = CommonSolve.solve(prob, solver, CP.NegLogDensity(); ϕ0c=res.ϕc, scenario, 
    #     epochs=3_000,
    #     #show_train_loss = Val(true)
    #     );
    exp.(res.ϕc.ϕqP.μζP) # very slightly off
    hp, hi_agg = HVI.predict_point(prob, res.ϕc; scenario, elbo_helpers = res.h0)
    res.h0.exp_ladJacTP[]
    res.h0.helpers_indiv[1].exp_ladJacTM[]
    sum(hi -> hi.exp_ladJacTM[], res.h0.helpers_indiv)
    res.h0.exp_ladJacTP[] * n_indiv_train
    sum(hi -> hi.exp_ladJacTM[], res.h0.helpers_indiv)

    if !call_only
        @test hp.θsP[:,1] ≈ θP_true atol=0.05
        @test mean(abs.(hi_agg.θsM .- θMs_true)) < 0.05
    end
    #hi_agg.θsM .- θMs_true
    () -> begin
        scatterplot(θMs_true[1,:], hi_agg.θsM[1,:])
        scatterplot(θMs_true[2,:], hi_agg.θsM[2,:])
        exp.(res.ϕc.ϕqP.μζP)
        #@test exp.(intϕqP(res.ϕ.ϕqP).μζP) ≈ θP_true atol = 0.1
        # run forward
        ϕ_tmp = (;res.ϕc.ϕg, ϕ0c.ϕqP, ϕ0c.ϕqI)
        hp0, hi_agg0 = HVI.predict_point(prob, ϕ0c; scenario, elbo_helpers = res.h0)
        hpt, hi_aggt = HVI.predict_point(prob, ϕ_tmp; scenario, elbo_helpers = res.h0)
        # @usingany UnicodePlots
        i_obs = 3
        #scatterplot(hi_agg.θsM[i_obs,:], θMs_true[i_obs,:])
        scatterplot(y_true[i_obs,:], hi_agg.y[i_obs,:])
        scatterplot(y_true[i_obs,:], hi_agg0.y[i_obs,:])
        scatterplot(y_true[i_obs,:], hi_aggt.y[i_obs,:])
        scatterplot(hi_aggt.y[i_obs,:], hi_agg.y[i_obs,:])
        sum(abs2, hi_agg0.y .- y_true)
        sum(abs2, hi_agg.y .- y_true)
        sum(abs2, hi_aggt.y .- y_true) # with true ζP much worse?
        scatterplot(θMs_true[1,:], hi_agg.θsM[1,:], )
        scatterplot(θMs_true[2,:], hi_agg.θsM[2,:])
    end
    # test on providing data as tuple rather than dataloader
    data_full = get_hybridproblem_train_dataloader(prob; scenario).data
    hp_, hi_agg_ = HVI.predict_point(prob, res.ϕc, data_full; scenario)
    @test hp_ == hp
    @test all(map((x,y) -> isapprox(x,y), hi_agg_, hi_agg))
    vcat(hi_agg_[1], hi_agg[1])
    vcat(hi_agg_[2], hi_agg[2])
    #
    exp.(res.ϕc.ϕqP.μζP) # ok before
    ϕ0c = res.ϕc
    ϕ0c.ϕqP
    res_elbo = CommonSolve.solve(rng, prob, solver, CP.NegElbo(); ϕ0c, scenario, 
        epochs=call_only ? 1 : 4_000,
        #show_train_loss = Val(true)
        patience = call_only ? 1 : 50,
        );
    res_elbo.ϕc.ϕqP
    exp.(res_elbo.ϕc.ϕqP.μζP) # ok before
    n_sample_pred = 60
    hp_stat, hi_agg_stat = HVI.predict_stat(rng, prob, res_elbo.ϕc; scenario, n_sample_pred,
        keys_predict_pop = (:ζsP, :θsP));
    @test eltype(hp_stat[1]) == eltype(hp_stat[2]) == eltype(ϕ0c.ϕqP)
    hp_stat.θsP[1,:]  
    #hp_stat.θsP[2,:]  # fails with :omitr0
    hi_agg_stat.θsM[1,:,1]
    hp = map(x -> x[:,Val(:mean)], hp_stat)
    hi_agg = map(x -> x[:,Val(:mean),:], hi_agg_stat)
    if !call_only 
        @test hp.θsP ≈ θP_true atol=0.2
        @test mean(abs.(hi_agg.θsM .- θMs_true)) < 0.05
        hi_std = map(x -> x[:,Val(:std),:], hi_agg_stat)
        hi_std.θsM[:,1]  # indiv_1
        hi_std.θsM[:,2]  # indiv_2  same magnitude
        hi_agg.θsM[:,1]  
        hi_agg.θsM[:,2]  
        # TODO test changed uncertainty and correlation
        @test res_elbo.ϕc.ϕqP.logσ_ζP != ϕ0c.ϕqP.logσ_ζP
        hcat(exp.(res_elbo.ϕc.ϕqP.logσ_ζP),exp.(ϕ0c.ϕqP.logσ_ζP))
    end
    # code tied to UniScalingApprox
    # hcat(exp.(res_elbo.ϕc.ϕqI.logσ_ζI_base .+ vcat(one(eltype(ϕ0c[1])),res_elbo.ϕc.ϕqI.logσ_ζI_offsets)), 
    #     exp.(ϕ0c.ϕqI.logσ_ζI_base .+ vcat(one(eltype(ϕ0c[1])),ϕ0c.ϕqI.logσ_ζI_offsets)))
    #        
    hp_samp, hi_agg_samp = HVI.sample_posterior(rng, prob, res_elbo.ϕc; 
        scenario, 
        n_sample_pred,
        );
    @test keys(hp_samp.θsP[:,1]) == keys(θP_true)
    @test size(hp_samp.θsP,2) == n_sample_pred
    @test keys(hi_agg_samp.θsM[:,1,1]) == keys(θMs_true[:,1])
    @test size(hi_agg_samp.θsM)[2:3] == (n_sample_pred, n_indiv_train)
    #
    # compare prediction uncertainty with observation uncertainty
    pred = hi_agg_samp.y
    pred_mean = mean(CA.getdata(pred); dims=2)[:,1,:]
    pred_sd = std(CA.getdata(pred); dims=2)[:,1,:]
    mean(pred_sd)
    # @usingany UnicodePlots
    # histogram(vec(pred_sd))
    exp(y_unc[1]/2) # will be larger than prediction uncertainty
 end

@testset "HybridSolverSite" begin
    scenario = scenario_base
    #scenario = Val((HVI._val_value(scenario_base)..., :driverNAN,))
    #scenario = Val((setdiff(HVI._val_value(scenario_base), (:covarK2,))..., :no_globals))
    test_scen(scenario; call_only = false)
end

# other scenarios in test_missingdriver.jl









