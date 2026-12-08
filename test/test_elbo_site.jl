ENV["MLDATADEVICES_SILENCE_WARN_NO_GPU"]="1" # suppress warning on missing CUDA
import Distributed
if Distributed.nprocs() == 1
    Distributed.addprocs(2)
else
    if Distributed.nworkers() < 2; Distributed.addprocs(2-Distributed.nworkers()); end
end

#Distributed.pmap((i) -> Threads.nthreads(), 1:Distributed.nworkers())

#using LinearAlgebra, BlockDiagonals
using LinearAlgebra
using StatsFuns: logistic

using Test
using HybridVariationalInference: HybridVariationalInference as CP
using HybridVariationalInference: HybridVariationalInference as HVI
using HybridVariationalInference
Distributed.@everywhere using HybridVariationalInference
using StableRNGs
using Random
using ComponentArrays: ComponentArrays as CA
#using TransformVariables
using Bijectors
import PreallocationTools as PAT
import JLD2
import Transducers
import PDMats

rng = StableRNG(1234)


n_covP0 = 0
n_covP2 = 2
n_cov = 3
n_θP = 3 
n_θM = 3 
n_M = n_θM + 1 # additional uncertainty scaling factor for ScalineApprox


import Lux
import Zygote
import Enzyme
import ForwardDiff
import DifferentiationInterface as DI

    # import SimpleChains
    isUsingSimpleChains = false
    #isUsingSimpleChains = true  # currently does not work with enyzem nor zygote
    #   and provides no general way to compute the pullback wrt. both covariates xM and ϕg
    function get_chains(n_M)
        if isUsingSimpleChains    
            # n_input = n_cov + n_covP0
            # chain0 = SimpleChains.SimpleChain(
            #         SimpleChains.static(n_input), # input dimension (optional)
            #         # dense layer with bias that maps to 8 outputs and applies `tanh` activation
            #         SimpleChains.TurboDense{true}(tanh, n_input * 4),
            #         SimpleChains.TurboDense{true}(tanh, n_input * 4),
            #         # dense layer without bias that maps to n outputs and `logistic` activation
            #         SimpleChains.TurboDense{false}(logistic, n_M)
            #     )
            # n_input = n_cov + n_covP2
            # chain2 = SimpleChains.SimpleChain(
            #         SimpleChains.static(n_input), # input dimension (optional)
            #         # dense layer with bias that maps to 8 outputs and applies `tanh` activation
            #         SimpleChains.TurboDense{true}(tanh, n_input * 4),
            #         SimpleChains.TurboDense{true}(tanh, n_input * 4),
            #         # dense layer without bias that maps to n outputs and `logistic` activation
            #         SimpleChains.TurboDense{false}(logistic, n_M)
            #     )
        else
            n_input = n_cov + n_covP0
            chain0 = Lux.Chain(
                # dense layer with bias that maps to 8 outputs and applies `tanh` activation
                Lux.Dense(n_input => n_input * 4, tanh),
                Lux.Dense(n_input * 4 => n_input * 4, tanh),
                # dense layer without bias that maps to n outputs and `logistic` activation
                Lux.Dense(n_input * 4 => n_M, logistic, use_bias = false)
            )
            n_input = n_cov + n_covP2
            chain2 = Lux.Chain(
                # dense layer with bias that maps to 8 outputs and applies `tanh` activation
                Lux.Dense(n_input => n_input * 4, tanh),
                Lux.Dense(n_input * 4 => n_input * 4, tanh),
                # dense layer without bias that maps to n outputs and `logistic` activation
                Lux.Dense(n_input * 4 => n_M, logistic, use_bias = false)
            )
            chain0, chain2
        end
    end
    chain0, chain2 = get_chains(n_M)
    g, ϕg = construct_ChainsApplicator(rng, chain0, Float32)
    ϕgv = collect(ϕg)
    #
    chain0M, chain2M = get_chains(n_θM)
    gM, ϕgM = construct_ChainsApplicator(rng, chain0M, Float32)
    ϕgvM = collect(ϕgM)
    #
    n_indiv_batch = 8
    n_MC = 3; n_MC_val = Val(3)
    n_obs = 4
    transP = Stacked((HVI.Exp(),),(1:n_θP,) )
    transM = Stacked((HVI.Exp(),),(1:n_θM,) )
    #
    #cor_ends = (P = [n_θP], M = [2, n_θM])
    cor_ends = (P = [2, n_θP], M = [n_θM])
    μζP = [-1, 0, 1.0]
    @assert length(μζP) == n_θP
    ϕqPc1 = CA.ComponentVector(
        μζP = μζP, 
        logσ_ζP = ones(n_θP) .* log(0.01),
        ρsP = [0.1],
        )
    ϕqIc1 = CA.ComponentVector(
        logσ_ζM = log.([0.02, 0.06, 0.04]), # make sure of length n_θM
        ρsM = [0.1, 0.2, 0.3], 
        )
    ϕqP = ϕqP2 = CA.getdata(ϕqPc1)
    ϕqI = CA.getdata(ϕqIc1)
    intϕqP = get_concrete(ComponentArrayInterpreter(ϕqPc1))
    intϕqI = get_concrete(ComponentArrayInterpreter(ϕqIc1))
    #
    xM = randn(eltype(ϕg),n_cov, n_indiv_batch)
    xP1 = randn(eltype(ϕqP), n_obs, n_indiv_batch)
    xPvec = CA.ComponentVector(
        S1=range(1.1; length=n_obs, step=0.1),
        S2=range(2.1; length=n_obs, step=0.1)
        )
    y_o1 = randn(eltype(ϕqP), n_obs, n_indiv_batch)
    y_unc1 = zeros(eltype(ϕqP), n_obs, n_indiv_batch) .+ 0.01
    indiv_args1 = (;xM, xP = xP1, y_o=y_o1, y_unc = y_unc1,
        datarow_valid = trues(n_obs, n_indiv_batch), i_indiv_train = 1:n_indiv_batch) 
    ϕm1 = CP.apply_model(g, xM, ϕg)
    #

    θP_tmplt = CA.ComponentVector(a1=1.0, a2=2.0, a3=3.0)
    θM_tmplt = CA.ComponentVector(b1=1.0, b2=2.0, b3=3.0)
    pbm_spec = @inferred PBMPopulationAppSpec(HVI.fθpop_dummy1!; 
        θP=θP_tmplt, θM=θM_tmplt, θFix=CA.ComponentVector{Float64}(), xPvec)
    pbm = @inferred get_PBModelApplicator(pbm_spec, ϕqP, n_MC_val)
    # test also using eachcol based variant of PBM function
    pbm_spec_col = @inferred PBMPopulationAppSpec(HVI.fθpop_dummy2!;
        θP=θP_tmplt, θM=θM_tmplt, θFix=CA.ComponentVector{Float64}(), xPvec)
    pbm_col = @inferred get_PBModelApplicator(pbm_spec_col, ϕqP, n_MC_val)
        
    nljoint_args_fix =(;
         f! = pbm, 
         fLogLik! = HVI.fLogLik_dummy!,
         #ax_θP = CA.getaxes(θP_tmplt)[1],
         #axθM = CA.getaxes(θM_tmplt)[1], 
         )
    nljoint_args_fix1 =(; nljoint_args_fix..., f! = get_PBModelApplicator(nljoint_args_fix.f!; n_MC_val = Val(1)))
    #
    ζP = randn(n_θP)
    ζsP = ζP .+ 0.1 * randn(n_θP, n_MC)
    #
    # without population covariates
    pbm_covar_indices0 = Int[]   # but better use nothing for efficient dispatch
    xMP0=zeros(eltype(xM), (size(xM,1)+ n_covP0), size(xM,2) * n_MC)
    xMP0_old=zeros(eltype(xM), size(xM,1) + n_covP0, size(xM,2))
    #ϕms0vz = CP.g_apply_oop(ϕg, xM, ζsP, pbm_covar_indices0, g, xMP0)[:,1,:] # sites equal
    ϕms0vz = CP.g_apply_oop(ϕgv, xM, ζsP, pbm_covar_indices0, g, xMP0)
    #ϕms0v = convert.(eltype(ϕqP), zero(ϕms0vz))
    ϕms0v = similar(ϕms0vz, eltype(ϕqP))
    CP.g_apply!(ϕms0v, ϕgv, xM, ζsP, pbm_covar_indices0, g, xMP0, false)
    ϕms0v == ϕms0vz
    # @usingany BenchmarkTools
    # @benchmark CP.g_apply!(ϕms0v, ϕgv, xM, ζsP, pbm_covar_indices0, g, xMP0)
    # tmpf = (ϕms0v, ϕgv, xM, ζsP, pbm_covar_indices0, g, xMP0) -> @allocated CP.g_apply!(ϕms0v, ϕgv, xM, ζsP, pbm_covar_indices0, g, xMP0)
    # tmpf(ϕms0v, ϕgv, xM, ζsP, pbm_covar_indices0, g, xMP0)
    # with providing nothing instead of an empty list, omit the n_mc dimension
    ϕms0z = CP.g_apply_oop(ϕgv, xM, ζsP, nothing, g, xMP0)
    ϕms0 = similar(ϕms0z, eltype(ϕqP))
    CP.g_apply!(ϕms0, ϕgv, xM, ζsP, nothing, g, xMP0, false)
    ϕms0 == ϕms0z

    #
    # with popuolation covariates
    pbm_covar_indices2 = Int[2,3]   
    g2, ϕg2 = construct_ChainsApplicator(rng, chain2, Float32)
    ϕg2v = collect(ϕg2)
    g2M, ϕg2M = construct_ChainsApplicator(rng, chain2M, Float32)
    ϕg2vM = collect(ϕg2M)
    xMP=zeros(eltype(xM), (size(xM,1)+ n_covP2), size(xM,2) * n_MC)
    ϕms2z = CP.g_apply_oop(ϕg2v, xM, ζsP, pbm_covar_indices2, g2, xMP)
    ϕms2 = similar(ϕms2z, eltype(ϕqP))
    CP.g_apply!(ϕms2, ϕg2v, xM, ζsP, pbm_covar_indices2, g2, xMP, false)
    ϕms2 == ϕms2z

    # preallocate helpers and shadows
    rnormPM = CP.prepare_rnorm(ϕqP; n_θP, n_θM, n_MC, n_indiv = n_indiv_batch)
    CP.randnPM!(rng, rnormPM)
    rnormPM_point = CP.prepare_rnorm(ϕqP; n_θP, n_θM, n_MC=1, n_indiv = n_indiv_batch)
    CP.randnPM!(rng, rnormPM_point)
    # size(rnormPM.P)
    approx_spec = CP.DiagonalHVIApproxSpec()
    approx = get_HVIApproximation(approx_spec; ϕqPc=ϕqPc1, ϕqIc=ϕqIc1)
    CP.randnPM!(rng, rnormPM)
    h0 = CP.prepare_elbo_helpers(approx_spec, ϕg, ϕqP; n_θP, n_θM, n_indiv_batch, n_MC, n_cov, n_covP = n_covP0, n_M, cor_ends, n_obs);
    h2 = CP.prepare_elbo_helpers(approx_spec, ϕg2, ϕqP; n_θP, n_θM, n_indiv_batch, n_MC, n_cov, n_covP = n_covP2, n_M, cor_ends, n_obs);
    CP.check_elbo_helpers(h0, xM, pbm_covar_indices0; n_ϕg = length(ϕg))
    CP.check_elbo_helpers(h2, xM, pbm_covar_indices2; n_ϕg = length(ϕg2))
    randn!(h0.θsP) # for testing should initialized to finite values
    randn!(h2.θsP) # for testing should initialized to finite values
    h0_point = CP.prepare_elbo_helpers(approx_spec, ϕg, ϕqP; n_θP, n_θM, n_indiv_batch, n_MC=1, n_cov, n_covP = n_covP0, n_M, cor_ends, n_obs);
    h2_point = CP.prepare_elbo_helpers(approx_spec, ϕg2, ϕqP; n_θP, n_θM, n_indiv_batch, n_MC=1, n_cov, n_covP = n_covP2, n_M, cor_ends, n_obs);
    CP.check_elbo_helpers(h0_point, xM, pbm_covar_indices0; n_ϕg = length(ϕg))
    CP.check_elbo_helpers(h2_point, xM, pbm_covar_indices2; n_ϕg = length(ϕg2))
    randn!(h0_point.θsP) # for testing should initialized to finite values
    randn!(h2_point.θsP) # for testing should initialized to finite values
    #
    approxM_spec = CP.MeanHVIApproxMatSpec()
    ρsMt = zeros(CP.sumn(n_θM-1))
    σt = [0.06, 0.08, 0.01]
    coef_logσ_ζMs = zeros(length(σt),2)
    coef_logσ_ζMs[:,1] .= log.(σt)
    ϕqIcM = CA.ComponentVector(coef_logσ_ζMs = coef_logσ_ζMs, ρsM=ρsMt)
    intϕqIM = get_concrete(ComponentArrayInterpreter(ϕqIcM))
    approxM = get_HVIApproximation(approxM_spec; ϕqPc=ϕqPc1, ϕqIc=ϕqIcM)
    h0M = CP.prepare_elbo_helpers(approxM_spec, ϕgM, ϕqP; n_θP, n_θM, n_indiv_batch, n_MC, n_cov, n_covP = n_covP0, n_M = n_θM, cor_ends, n_obs);
    h2M = CP.prepare_elbo_helpers(approxM_spec, ϕg2M, ϕqP; n_θP, n_θM, n_indiv_batch, n_MC, n_cov, n_covP = n_covP2, n_M = n_θM, cor_ends, n_obs);
    randn!(h0M.θsP) # for testing should initialized to finite values
    randn!(h2M.θsP) # for testing should initialized to finite values
    #
    ϕqIcS = CA.ComponentVector(;logσ_ζI_base = ϕqIc1.logσ_ζM[1], logσ_ζI_offsets = ϕqIc1.logσ_ζM[2:end] .- ϕqIc1.logσ_ζM[1], ϕqIc1.ρsM)
    intϕqIS = get_concrete(ComponentArrayInterpreter(ϕqIcS))
    approxS_spec = MeanUniScalingHVIApproxSpec()
    approxS = get_HVIApproximation(approxS_spec, ϕqPc=ϕqPc1, ϕqIc=ϕqIcS)
    h0S = prepare_elbo_helpers(approxS_spec, ϕg, ϕqP; n_θP, n_θM, n_indiv_batch, n_MC, n_cov, n_covP = n_covP0, n_M, cor_ends, n_obs)
    h2S = prepare_elbo_helpers(approxS_spec, ϕg2, ϕqP; n_θP, n_θM, n_indiv_batch, n_MC, n_cov, n_covP = n_covP2, n_M, cor_ends, n_obs)
    h2S_point = CP.prepare_elbo_helpers(approxS_spec, ϕg2, ϕqP; n_θP, n_θM, n_indiv_batch, n_MC=1, n_cov, n_covP = n_covP2, n_M, cor_ends, n_obs)
    randn!(h0S.θsP) # for testing should initialized to finite values
    randn!(h2S.θsP) # for testing should initialized to finite values
    randn!(h2S_point.θsP) # for testing should initialized to finite values

#-------------------------------------------------------------
@testset "_setU_scaled!" begin
    ϕqIc = intϕqI(ϕqI)
    U = zeros(n_θM, n_θM)
    CP._setU_scaled!(U, ϕqIc.ρsM)
    @test diag(U' * U) ≈ ones(eltype(U), n_θM)
    v = zeros(n_θM)
    CP._setρ_unscaled!(v, U)
    @test v ≈ ϕqIc.ρsM
end

@testset "sample_ζsP! Uniscaling" begin
    σt = [0.06, 0.08, 0.01]
    approxS = MeanUniScalingHVIApproximation(σt[1])
    n_MCt = 10_000
    rnormPt = randn(n_θP, n_MCt)
    μζP = similar(rnormPt)
    μζPt = similar(μζP[:,1])
    ζsP_resid = similar(rnormPt)
    logσ_ζPt = zeros(n_θP)
    Σct = PDMats.PDMat([1.0 0.8 0.0; 0.8 1.0 0.0; 0.0 0.0 1.0])
    Ut = cholesky(Σct).U
    ρst = zeros(1)  #zeros(CP.sumn(n_θP-1))
    CP._setρ_unscaled!(ρst, Ut[1:2,1:2])
    ϕqPct = CA.ComponentVector(μζP = [-1.0, 0.0, 1.0], logσ_ζP=log.(σt), ρsP=ρst)
    h2M = CP.prepare_elbo_helpers(approxS_spec, ϕg, ϕqP; n_θM, n_θP, n_indiv_batch, n_MC = n_MCt, 
        n_cov, n_covP = n_covP0, n_M, cor_ends, use_diff_cache=Val(false), n_obs)
    CP.sample_ζsP!(μζPt, ζsP_resid, logσ_ζPt, approxS, rnormPt, ϕqPct, cor_ends.P, h2M.sample_buffers)
    μζP .= μζPt .+ ζsP_resid
    @test vec(mean(μζP, dims=2)) ≈ ϕqPct.μζP atol=0.01
    @test cor(μζP[1,:], μζP[2,:]) ≈ Σct[1,2] atol=0.03
    @test cor(μζP[1,:], μζP[3,:]) ≈ Σct[1,3] atol=0.03
    @test cor(μζP[2,:], μζP[3,:]) ≈ Σct[2,3] atol=0.03
    @test std(μζP[1,:]) ≈ σt[1] atol=0.01
    @test std(μζP[2,:]) ≈ σt[2] atol=0.01
    @test std(μζP[3,:]) ≈ σt[3] atol=0.01  
    function alloc_samplesample_ζsP(μζP, ζsP_resid, logσ_ζP, approx, rnormP, ϕqPc, cor_endsP, sample_buffers)
        CP.sample_ζsP!(μζP, ζsP_resid, logσ_ζP, approx, rnormP, ϕqPc, cor_endsP, sample_buffers)
        @allocated CP.sample_ζsP!(μζP, ζsP_resid, logσ_ζP, approx, rnormP, ϕqPc, cor_endsP, sample_buffers)
    end
    @test alloc_samplesample_ζsP(μζPt, ζsP_resid, logσ_ζPt, approxS, rnormPt, ϕqPct, cor_ends.P, h2M.sample_buffers) == 0
    function loop_samplesample_ζsP(n, ζsP, ζsPt_resid, logσ_ζP, approx, rnormP, ϕqPc, cor_endsP, sample_buffers) 
        for i in 1:n
            CP.sample_ζsP!(ζsP, ζsPt_resid, logσ_ζP, approx, rnormP, ϕqPc, cor_endsP, sample_buffers)
        end
    end
    #@profview_allocs loop_samplesample_ζsP(10_000, ζsPt, logσ_ζPt, approxS, rnormPt, ϕqPct, cor_ends.P, h2M.sample_buffers)
end

@testset "sample_ζsM!" begin
    #---- Diagonal Approximation
    ϕqIc = intϕqI(ϕqI)
    h0_1 = h0.helpers_indiv[1]
    # test allocation
    ϕm = rand(n_θM+1, n_MC)
    j = 3
    # wrap inside function to aovid allocation due to boxing type unstable globals
    ((ϕm, n_θM,j) -> @allocated ϕm[:,j][1:n_θM])(ϕm,n_θM,j)
    ((ϕm,n_θM,j) -> @allocated view(ϕm,1:n_θM,j))(ϕm, n_θM,j)  
    rnormM1 = rnormPM.M[1]
    ζsM = similar(rnormM1)
    logσ_ζM = zeros(n_θM)
    sample_buffers = h0_1.sample_buffers
    CP.sample_ζsM!(ζsM, logσ_ζM, approx, rnormM1, ϕqIc, ϕm, cor_ends.M, sample_buffers)
    @test ((ζsM, logσ_ζM, approx, rnormM1, ϕqIc, ϕm, cor_endsM, sample_buffers) -> @allocated CP.sample_ζsM!(ζsM, logσ_ζM, approx, rnormM1, ϕqIc, ϕm, cor_endsM, sample_buffers))(
        ζsM, logσ_ζM, approx, rnormM1, ϕqIc, ϕm, cor_ends.M, sample_buffers) == 0
    #
    # vector version
    ϕm1 = ϕm[:,1] 
    CP.sample_ζsM!(ζsM, logσ_ζM, approx, rnormM1, ϕqIc, ϕm1, cor_ends.M, sample_buffers)
    #allocations because h1 is global
    #  @allocated CP.sample_ζsM!(ζsM, logσ_ζM, rnormM1, ϕqIc, ϕm1, buffer_nθM)
    tmpf1 = (ζsM, logσ_ζM, approx, rnormM1, ϕqIc, ϕm1, cor_endsM, sample_buffers) -> @allocated CP.sample_ζsM!(ζsM, logσ_ζM, approx, rnormM1, ϕqIc, ϕm1, cor_endsM, sample_buffers)
    @test tmpf1(ζsM, logσ_ζM, approx, rnormM1, ϕqIc, ϕm1, cor_ends.M, sample_buffers)  == 0

    # capture global variables in closure to avoid allocations
    get_f_fd1 = (h1, intϕqI, approx::AbstractHVIApproximation, cor_endsM) -> (ϕqP, ϕm1, rnormM1, template) -> begin
        local ϕqIc = intϕqI(ϕqP) # without local allocations by @safetestset, shadows global
        local ζsMb = PAT.get_tmp(h1.ζsM, template)
        local logσ_ζMb = PAT.get_tmp(h1.logσ_ζM, template)
        local sample_buffers = h1.sample_buffers
        CP.sample_ζsM!(ζsMb, logσ_ζMb, approx, rnormM1, ϕqIc, ϕm1, cor_endsM, sample_buffers)
        sum(ζsMb) + sum(logσ_ζMb)
    end
    f_fd1 = get_f_fd1(h0_1, intϕqI, approx, cor_ends.M)
        # grad_ϕq = ForwardDiff.gradient(f_fd1, ϕqP)
        # ϕqd = convert.(typeof(ForwardDiff.Dual(ϕqP[1])), ϕqP)
        # @allocated f_fd1(ϕqd)
    # vector version
    ϕqd = convert.(typeof(ForwardDiff.Dual(ϕqP[1])), ϕqP)
    f_fd1(ϕqP, ϕm1, rnormM1, ϕqP)
    f_fd1(ϕqd, ϕm1, rnormM1, ϕqd)
    @test (@allocated f_fd1(ϕqP, ϕm1, rnormM1, ϕqP)) == 0
    @test (@allocated f_fd1(ϕqd, ϕm1, rnormM1, ϕqd)) == 0
    # matrix version
    f_fd1(ϕqP, ϕm1, rnormM1, ϕqP)
    f_fd1(ϕqd, ϕm, rnormM1, ϕqd)
    @test (@allocated f_fd1(ϕqP, ϕm, rnormM1, ϕqP)) == 0
    @test (@allocated f_fd1(ϕqd, ϕm, rnormM1, ϕqd)) == 0

    #--- MeanHVIApproxMatSpec
    approx2_spec = MeanHVIApproxMatSpec()
    n_MCt = 10_000
    rnormM1t = randn(n_θM, n_MCt)
    ζsMt = similar(rnormM1t) # space for sampled results
    # prescribe uncertainty and correlation and create corresponding parameters
    logσ_ζMt = zeros(n_θM)
    μt = randn(n_θM) 
    ϕmt = repeat(μt, 1, n_MCt)
    Σct = PDMats.PDMat([1.0 0.8 0.6; 0.8 1.0 0.8; 0.6 0.8 1.0])
    Ut = cholesky(Σct).U
    ρsMt = zeros(CP.sumn(n_θM-1))
    CP._setρ_unscaled!(ρsMt, Ut)
    σt = [0.06, 0.08, 0.01]
    coef_logσ_ζMs = zeros(length(σt),2)
    coef_logσ_ζMs[:,1] .= log.(σt)
    ϕqIcM = CA.ComponentVector(coef_logσ_ζMs = coef_logσ_ζMs, ρsM=ρsMt)
    approx2 = get_HVIApproximation(approx2_spec; ϕqPc=ϕqPc1, ϕqIc=ϕqIcM)
    h2M = CP.prepare_elbo_helpers(approx2_spec, ϕg, ϕqP; n_θP, n_θM, n_indiv_batch, n_MC = n_MCt, 
        n_cov, n_covP = n_covP0, n_M, cor_ends, use_diff_cache=Val(false), n_obs)
    CP.sample_ζsM!(ζsMt, logσ_ζMt, approx2, rnormM1t, ϕqIcM, ϕmt, cor_ends.M, h2M.helpers_indiv[1].sample_buffers)
    @test vec(mean(ζsMt, dims=2)) ≈ μt atol=0.01
    @test cor(ζsMt[1,:], ζsMt[2,:]) ≈ Σct[1,2] atol=0.02
    @test cor(ζsMt[1,:], ζsMt[3,:]) ≈ Σct[1,3] atol=0.02
    @test cor(ζsMt[2,:], ζsMt[3,:]) ≈ Σct[2,3] atol=0.02
    @test std(ζsMt[1,:]) ≈ σt[1] atol=0.01
    @test std(ζsMt[2,:]) ≈ σt[2] atol=0.01
    @test std(ζsMt[3,:]) ≈ σt[3] atol=0.01  
    @test ((ζsM, logσ_ζM, approx, rnormM1, ϕqIc, ϕm, cor_endsM, sample_buffers) -> 
        @allocated CP.sample_ζsM!(ζsM, logσ_ζM, approx, rnormM1, ϕqIc, ϕm, cor_endsM, sample_buffers))(
        ζsMt, logσ_ζMt, approx2, rnormM1t, ϕqIcM, ϕmt, cor_ends.M, h2M.helpers_indiv[1].sample_buffers) == 0
    function loop_samplesample_ζsM(n, ζsM, logσ_ζM, approx, rnormM1, ϕqIc, ϕm, cor_endsM, sample_buffers) 
        for i in 1:n
            CP.sample_ζsM!(ζsM, logσ_ζM, approx, rnormM1, ϕqIc, ϕm, cor_endsM, sample_buffers)
        end
    end
    #@profview_allocs loop_samplesample_ζsM(1000, ζsMt, logσ_ζMt, approx2, rnormM1t, ϕqIcM, ϕmt, cor_ends.M, h2M.helpers_indiv[1].sample_buffers)
    @allocated loop_samplesample_ζsM(1000, ζsMt, logσ_ζMt, approx2, rnormM1t, ϕqIcM, ϕmt, cor_ends.M, h2M.helpers_indiv[1].sample_buffers)

    #---- MeanUniScalingHVIApproxSpec Matrix version
    σt = [0.06, 0.08, 0.01]
    approxS2_spec = MeanUniScalingHVIApproxSpec()
    n_MCt = 10_000
    rnormM1t = randn(n_θM, n_MCt)
    ζsMt = similar(rnormM1t) # space for sampled results
    logσ_ζMt = zeros(n_θM)
    μt = randn(n_θM) 
    scale_fac = 1.2
    ϕm_scaling = logistic(log(scale_fac))
    ϕmt = repeat(vcat(μt, ϕm_scaling), 1, n_MCt)
    # prescribe correlation structure for testing and produce corresponding parameters
    Σct = PDMats.PDMat([1.0 0.8 0.6; 0.8 1.0 0.8; 0.6 0.8 1.0])
    Ut = cholesky(Σct).U
    ρsMt = zeros(CP.sumn(n_θM-1))
    CP._setρ_unscaled!(ρsMt, Ut)
    σt_scaled = σt .* scale_fac
    ϕqIcM = CA.ComponentVector(logσ_ζI_base = log.(σt[1]), logσ_ζI_offsets=(log.(σt[2:end]) .- log(σt[1])), ρsM=ρsMt)
    approxS2 = get_HVIApproximation(approxS2_spec; ϕqPc=ϕqPc1, ϕqIc=ϕqIcM)
    #MeanUniScalingHVIApproximation(log(σt[1]))
    local h2S2
    h2S2 = CP.prepare_elbo_helpers(approxS2_spec, ϕg, ϕqP; n_θP, n_θM, n_indiv_batch, n_MC = n_MCt, 
        n_cov, n_covP = n_covP0, n_M, cor_ends, n_obs, use_diff_cache=Val(false))
    CP.sample_ζsM!(ζsMt, logσ_ζMt, approxS2, rnormM1t, ϕqIcM, ϕmt, cor_ends.M, h2S2.helpers_indiv[1].sample_buffers)
    @test vec(mean(ζsMt, dims=2)) ≈ μt atol=0.01
    @test cor(ζsMt[1,:], ζsMt[2,:]) ≈ Σct[1,2] atol=0.02
    @test cor(ζsMt[1,:], ζsMt[3,:]) ≈ Σct[1,3] atol=0.02
    @test cor(ζsMt[2,:], ζsMt[3,:]) ≈ Σct[2,3] atol=0.02
    @test std(ζsMt; dims=2) ≈ σt_scaled atol=0.01
    @test ((ζsM, logσ_ζM, approx, rnormM1, ϕqIc, ϕm, cor_endsM, sample_buffers) -> 
        @allocated CP.sample_ζsM!(ζsM, logσ_ζM, approx, rnormM1, ϕqIc, ϕm, cor_endsM, sample_buffers))(
        ζsMt, logσ_ζMt, approxS2, rnormM1t, ϕqIcM, ϕmt, cor_ends.M, h2S2.helpers_indiv[1].sample_buffers) == 0
    #@profview_allocs loop_samplesample_ζsM(1000, ζsMt, logσ_ζMt, approxS, rnormM1t, ϕqIcM, ϕmt, cor_ends.M, h2S.helpers_indiv[1].sample_buffers)
    @allocated loop_samplesample_ζsM(1000, ζsMt, logσ_ζMt, approxS2, rnormM1t, ϕqIcM, ϕmt, cor_ends.M, h2S2.helpers_indiv[1].sample_buffers)
end

@testset "compute_nelboi_z!" begin
    ϕqIc = intϕqI(ϕqI)
    ϕqPc = intϕqP(ϕqP)
    @assert keys(indiv_args1)[1] == :xM
    loss_mode = CP.NegElbo()
    xM = indiv_args1.xM; r2end = 2:length(indiv_args1)
    nljoint_args_inds = NamedTuple{keys(indiv_args1)[r2end]}(values(indiv_args1)[r2end])
    CP.sample_ζsP!(h0.μζP, h0.ζsP_resid, h0.logσ_ζP, approx, rnormPM.P, ϕqPc, cor_ends.P, h0.sample_buffers) # n_P * n_MC
    h0.ζsP .= h0.μζP .+ h0.ζsP_resid
    CP.g_apply!(h0.ϕms, ϕg, xM, h0.ζsP, nothing, g, h0.xMP, false)     
    hi1 = h0.helpers_indiv[1]
    nljoint_args_ind1 = NamedTuple{keys(nljoint_args_inds)}(
        first(zip_eachlastdims(nljoint_args_inds)))
    rnormM1 = rnormPM.M[1]
    ϕms1 = h0.ϕms[:,1]
    θsP1 = h0.θsP
    CP.compute_nelboi_z!(hi1, CP.NegElbo(), approx, rnormM1, nljoint_args_ind1, ϕms1, ϕqIc, θsP1, 
        cor_ends.M, transM, nljoint_args_fix, n_indiv_batch, n_indiv_batch)     
    #@code_warntype CP.compute_nelboi_z!(hi1, rnormM1, nljoint_args_ind1, ϕms1, ϕqIc, θsP1)
    # need two wrap in tmpf to avoid allocations due to boxing
    function tmpf(hi, loss_mode, approx, rnormM1, nljoint_args_ind1, ϕms1, ϕqIc, θsP1, cor_endsM, transM, nljoint_args_fix, n_indiv_train, n_site)
        @test (@allocated CP.compute_nelboi_z!(hi, loss_mode, approx, rnormM1, nljoint_args_ind1, ϕms1, 
            ϕqIc, θsP1, cor_endsM, transM, nljoint_args_fix, n_indiv_train, n_site)) == 0
    end
    tmpf(hi1, CP.NegElbo(), approx, rnormM1, nljoint_args_ind1, ϕms1, ϕqIc, θsP1, cor_ends.M, transM, nljoint_args_fix, n_indiv_batch, n_indiv_batch)
    CP.compute_nelboi_z!(hi1, CP.NegLogDensity(), approx, rnormM1, nljoint_args_ind1, ϕms1, ϕqIc, θsP1, 
        cor_ends.M, transM, nljoint_args_fix, n_indiv_batch, n_indiv_batch)     
    tmpf(hi1, CP.NegLogDensity(), approx, rnormM1, nljoint_args_ind1, ϕms1, ϕqIc, θsP1, cor_ends.M, transM, nljoint_args_fix, n_indiv_batch, n_indiv_batch)
    #
    # test with views as input to compute_nelboi_z! and differnt ϕm per MC
    h21 = h2.helpers_indiv[1]
    CP.g_apply!(h2.ϕms_mcs, ϕg2, xM, h2.ζsP, pbm_covar_indices2, g2, h2.xMP, false)     
    ϕm = randn!(similar(h2.ϕms_mcs[:,:,1]))
    inputs = CA.ComponentVector(ϕqIc=ϕqIc, ϕm = ϕm, θsP= θsP1)
    CP.compute_nelboi_z!(h21, CP.NegElbo(), approx, rnormM1, nljoint_args_ind1, inputs.ϕm, inputs.ϕqIc, 
        inputs.θsP, cor_ends.M, transM, nljoint_args_fix, n_indiv_batch, n_indiv_batch)
    # with 
    ϕms1_ = view(inputs, Val(:ϕm))
    ϕqIc_ = view(inputs, Val(:ϕqIc))
    θsP1_ = view(inputs, Val(:θsP))
    function loop_compute_nelboi_z(n, h21, loss_mode, approx, rnormM1, nljoint_args_ind1, ϕms1_, ϕqIc_, θsP1_, cor_endsM, transM, nljoint_args_fix, n_indiv_train, n_site)
        for _ in 1:n
            @noinline CP.compute_nelboi_z!(h21, loss_mode, approx, rnormM1, nljoint_args_ind1, ϕms1_, ϕqIc_, θsP1_, cor_endsM, transM, nljoint_args_fix, n_indiv_train, n_site)
        end
        nothing
    end
    function alloc_compute_nelboi_z(h21, loss_mode, approx, rnormM1, nljoint_args_ind1, ϕms1_, ϕqIc_, θsP1_, cor_endsM, transM, nljoint_args_fix, n_indiv_train, n_site)
        # avoid global variables -> pass them through function
        loop_compute_nelboi_z(1, h21, loss_mode, approx, rnormM1, nljoint_args_ind1, ϕms1_, ϕqIc_, θsP1_, cor_endsM, transM, nljoint_args_fix, n_indiv_train, n_site) # thorough warmup
        #@profview_allocs loop_compute_nelboi_z(10_000,h21, loss_mode, approx, rnormM1, nljoint_args_ind1, ϕms1_, ϕqIc_, θsP1_, cor_endsM, transM, nljoint_args_fix, n_indiv_train, n_site)
        @test (@allocated loop_compute_nelboi_z(100,h21, loss_mode, approx, rnormM1, nljoint_args_ind1, ϕms1_, ϕqIc_, θsP1_, cor_endsM, transM, nljoint_args_fix, n_indiv_train, n_site)) == 0
    end
    alloc_compute_nelboi_z(h21, CP.NegElbo(), approx, rnormM1, nljoint_args_ind1, ϕms1_, ϕqIc_, θsP1_, cor_ends.M, transM, nljoint_args_fix, n_indiv_batch, n_indiv_batch)
    alloc_compute_nelboi_z(h21, CP.NegLogDensity(), approx, rnormM1, nljoint_args_ind1, ϕms1_, ϕqIc_, θsP1_, cor_ends.M, transM, nljoint_args_fix, n_indiv_batch, n_indiv_batch)
    # 
    gradh2 = @inferred CP.prepare_gradelbo_helpers(inputs.ϕqIc, inputs.ϕm, inputs.θsP, ϕg, ϕqPc, approx; 
        pbm_covar_indices=pbm_covar_indices2, n_workers=1,
        h=h2, rnormMi = rnormPM.M[1], nljoint_args_indi=nljoint_args_ind1,
        n_indiv_train = n_indiv_batch, n_indiv_batch, n_cov, cor_ends, transP, transM, nljoint_args_fix, loss_mode, n_MC_val);
    hw_channel = gradh2.hw_channel;
    # alternative: invoke forwarddiff_grad_nelboi_z! with ϕqIc_ and θsP_ as views,
    # passing dϕmvecs as the plain array. The views are created once *outside* the
    # measured region so that their construction is not counted by @allocated.
    function loop_forwarddiff_grad_nelboi_z(n, hi, rnormM, nljoint_args_indi, ϕm_, i, cl, omit_gradient)
        for _ in 1:n
            @noinline CP.forwarddiff_grad_nelboi_z!(hi, rnormM, nljoint_args_indi, ϕm_, i, cl, omit_gradient)
        end
        nothing
    end
    ϕm_   = view(inputs, Val(:ϕm))
    ϕqIc_ = view(inputs, Val(:ϕqIc))
    θsP_  = view(inputs, Val(:θsP))
    dϕmvecs = gradh2.dϕmvecs
    dθsP = gradh2.dθsP
    # need to set θsP_ and ϕqIc_ in hw_channel to pass to 
    CP.with_each_channel_element(gradh2.hw_channel) do hwi_tup
        hwi, _ = hwi_tup
        copyto!(subarray(hwi.θsP_ϕm_ϕqI_vv,Val(1)), θsP_)
        copyto!(subarray(hwi.θsP_ϕm_ϕqI_vv,Val(3)), CA.getdata(ϕqIc_))
    end
    cl = HVI.ForwardDiffGradNelboiZCl(
        approx, ϕqIc, gradh2.dϕmvecs, gradh2.hw_channel, cor_ends.M, transM,
        Val(keys(nljoint_args_ind1)), nljoint_args_fix, n_indiv_batch, loss_mode, n_MC_val)    
   function alloc_forwarddiff_grad_nelboi_z(hi, rnormM, nljoint_args_indi, ϕm_, i, cl)
        loop_forwarddiff_grad_nelboi_z(1, hi, rnormM, nljoint_args_indi, ϕm_, i, cl, true)
        @test (@allocated loop_forwarddiff_grad_nelboi_z(100, hi, rnormM, nljoint_args_indi, ϕm_, i, cl, true)) == 0
        loop_forwarddiff_grad_nelboi_z(1, hi, rnormM, nljoint_args_indi, ϕm_, i, cl, nothing)
        @test (@allocated loop_forwarddiff_grad_nelboi_z(100, hi, rnormM, nljoint_args_indi, ϕm_, i, cl, nothing)) == 0
    end
    alloc_forwarddiff_grad_nelboi_z(h21, rnormPM.M[1], nljoint_args_ind1, ϕm_, 1, cl)

    #@usingany Cthulhu
    #@descend_code_warntype tmp_g(h21, rnormM1, nljoint_args_ind1, inputs, 1, dϕmvecs, nothing, hw_channel)
    #@descend_code_warntype tmp_g2(h21, rnormM1, nljoint_args_ind1, inputs, 1, dϕmvecs, nothing, hw_channel)
    #@usingany BenchmarkTools
    #@benchmark tmp_g($h21, $rnormM1, $nljoint_args_ind1, $inputs, 1, $dϕmvecs, true, $hw_channel)
    #@profview_allocs loop_forwarddiff_grad_nelboi_z(10_000, h21, approx, rnormM1, nljoint_args_ind1, 1,  ϕm_, ϕqIc_, θsP_, dϕmvecs, dθsP,   hw_channel,          nothing,       cor_ends.M, transM,         nljoint_args_fix, n_MC_val)

    approx2 = MeanHVIApproximation()
    hiM1 = h0M.helpers_indiv[1]
    coef_logσ_ζMs = zeros(length(ϕqIc.logσ_ζM),2)
    coef_logσ_ζMs[:,1] .= ϕqIc.logσ_ζM
    ϕqIcM = CA.ComponentVector(coef_logσ_ζMs = coef_logσ_ζMs, ρsM=ϕqIc.ρsM)
    ϕmsM = randn!(similar(h0M.ϕms_mcs[1:n_θM,:,1])) # g here, gives more components Scaling
    @test isfinite(CP.compute_nelboi_z!(hiM1, CP.NegElbo(), approx2, rnormM1, nljoint_args_ind1, 
        ϕmsM, ϕqIcM, θsP1, cor_ends.M, transM, nljoint_args_fix, n_indiv_batch, n_indiv_batch))
    function alloc_compute_nelboi_zM!(hiM1, approx2, rnormM1, nljoint_args_ind1, 
        ϕmsM, ϕqIcM, θsP1, cor_endsM, transM, nljoint_args_fix, n_indiv_train, n_site)
        @test (@allocated CP.compute_nelboi_z!(hiM1, CP.NegElbo(), approx2, rnormM1, nljoint_args_ind1, 
        ϕmsM, ϕqIcM, θsP1, cor_endsM, transM, nljoint_args_fix, n_indiv_train, n_site)) == 0 
    end
    alloc_compute_nelboi_zM!(hiM1, approx2, rnormM1, nljoint_args_ind1, 
        ϕmsM, ϕqIcM, θsP1, cor_ends.M, transM, nljoint_args_fix, n_indiv_batch, n_indiv_batch)
end

@testset "pullback_g_apply!" begin
    #     @test ϕms0 == ϕms0z
    #     @test ϕms2 == ϕms2z
    #     @test size(ϕms0) == (n_M, n_site) 
    #     @test size(ϕms2) == (n_M, n_MC, n_site) 
    #     () -> begin # gradient(sum)
    #         gr_zygote = Zygote.gradient((ϕg2) -> sum(CP.g_apply_oop(ϕg2, xM, ζP, pbm_covar_indices2, g2, xMP)), ϕg2v )
    #         s, pullback_s_zygote = Zygote.pullback((ϕg2) -> sum(CP.g_apply_oop(ϕg2, xM, ζP, pbm_covar_indices2, g2, xMP)), ϕg2v )
    #         #gr_zygote2 = pullback_s_zygote(ones(eltype(ϕg2v), size(ϕg2v)...))
    #         gr_zygote2 = pullback_s_zygote(one(eltype(ϕg2v)))
    #         @test gr_zygote2[1] ≈ gr_zygote[1]
    #         y, pullback_zygote = Zygote.pullback((ϕg2) -> CP.g_apply_oop(ϕg2, xM, ζP, pbm_covar_indices2, g2, xMP), ϕg2v )
    #         gr_zygote3 = pullback_zygote(ones(eltype(y), size(y)...))
    #         gr_zygote3[1] ≈ gr_zygote[1]
    #     end
    #     # 
    #     # concatenate function f3(g(ϕ_g))
    #     f3 = (x) -> sum(3.0 .* x)
    #     CP.g_apply_oop(ϕg2, xM, ζsP, pbm_covar_indices2, g2, xMP)
    #     # one pass of composed function
    #     gr_zygote = Zygote.gradient((ϕg2, ζsP) -> f3(CP.g_apply_oop(ϕg2, xM, ζsP, pbm_covar_indices2, g2, xMP)), ϕg2v, ζsP )
    #     s, pullback_s_zygote = Zygote.pullback((ϕg2) -> f3(CP.g_apply_oop(ϕg2, xM, ζsP, pbm_covar_indices2, g2, xMP)), ϕg2v )
    #     gr_zygote2 = pullback_s_zygote(one(eltype(s)))
    #     @test gr_zygote2[1] ≈ gr_zygote[1]
    #     # mixed AD, differentiate f3 by FowardDiff and pull back through g
    #     y_oop = CP.g_apply_oop(ϕg2, xM, ζsP, pbm_covar_indices2, g2, xMP)
    #     #gr_h = Zygote.gradient(y -> sum(f3(y)), y1)[1]
    #     gr_h = ForwardDiff.gradient(y -> sum(f3(y)), y_oop)
    #     y, pullback_zygote = Zygote.pullback((ϕg2) -> CP.g_apply_oop(ϕg2, xM, ζsP, pbm_covar_indices2, g2, xMP), ϕg2v )
    #     @test y == y_oop
    #     gr_zygote3 = pullback_zygote(gr_h)
    #     gr_zygote3[1] ≈ gr_zygote[1]
    #     #
    #     dϕg = zero(ϕg2v)
    #     dζsP = zero(ζsP)
    #     #Enzyme.make_one!(y)
    #     y .= rand()
    #     dϕg .= rand() # check that initial values do not effect result
    #     dζsP .= rand() # check that initial values do not effect result
    #     dy = convert.(eltype(y), gr_h)
    #     CP.pullback_g_apply!(y, dϕg, dζsP, dy, ϕg2v, xM, ζsP, pbm_covar_indices2, g2, h)
    #     @test y == y_oop
    #     @test dϕg ≈ gr_zygote[1]
    #     @test dζsP ≈ gr_zygote[2] rtol=1e-3
    #     @test dy ≈ gr_h # not modified
    #     #@benchmark CP.pullback_g_apply!(y, dϕg, dy, ϕg2v, xM, ζsP, pbm_covar_indices2, g2, h)
    #     #
        # () -> begin # explicitly splitting the forward and backward pass
        #     # they get cached anymay and require allocating the Duplicated Wrappers twice
        #     #   hence there is no performance benefit
        #     # Compile once outside the hot loop
        #     fwd, rev = Enzyme.autodiff_thunk(
        #         Enzyme.ReverseSplitNoPrimal,
        #         Enzyme.Const{typeof(g_apply!)},
        #         Enzyme.Const,
        #         Enzyme.Duplicated{typeof(y)},
        #         Enzyme.Duplicated{typeof(ϕg2v)},
        #         Enzyme.Const{typeof(xM)},
        #         Enzyme.Const{typeof(ζP)},
        #         Enzyme.Const{typeof(pbm_covar_indices2)},
        #         Enzyme.Const{typeof(g2)},
        #         Enzyme.Duplicated{typeof(h.xMP)}
        #     )
        #     # take care, dy is also modified
        #     function grad2_g_apply!(y, dϕg, dy, ϕg, xM, ζP, pbm_covar_indices, g, h, fwd, rev)
        #         fill!(dϕg, zero(eltype(dϕg)))
        #         fill!(h.dxMP,  zero(eltype(h.dxMP)))
        #         copyto!(h.dy, dy) # copy to avoid modifying dy
        #         tape, _, _ = fwd(
        #             Enzyme.Const(g_apply!),
        #             Enzyme.Duplicated(y, h.dy),
        #             Enzyme.Duplicated(ϕg, dϕg),
        #             Enzyme.Const(xM),
        #             Enzyme.Const(ζP),
        #             Enzyme.Const(pbm_covar_indices),
        #             Enzyme.Const(g),
        #             Enzyme.Duplicated(h.xMP, h.dxMP)
        #         )
        #         rev(
        #             Enzyme.Const(g_apply!),
        #             Enzyme.Duplicated(y, h.dy),
        #             Enzyme.Duplicated(ϕg, dϕg),
        #             Enzyme.Const(xM),
        #             Enzyme.Const(ζP),
        #             Enzyme.Const(pbm_covar_indices),
        #             Enzyme.Const(g),
        #             Enzyme.Duplicated(h.xMP, h.dxMP),
        #             tape
        #         )
        #         return nothing
        #     end

    #         dy = convert.(eltype(y), gr_h) 
    #         grad2_g_apply!(y, dϕg, dy, ϕg2v, xM, ζP, pbm_covar_indices2, g2, h, fwd, rev)
    #         @test y == y_oop
    #         @test dϕg ≈ gr_zygote[1]
    #         @test dy ≈ gr_h # not modified
    #         #@usingany BenchmarkTools
    #         #@benchmark grad2_g_apply!(y, dϕg, dy, ϕg2v, xM, ζP, pbm_covar_indices2, g2, h, fwd, rev)
    #     end
end

@testset "pullback_sample_ζsP!" begin
    #     ϕqPc = intϕqP(ϕqP)
    #     rnormP = zero(ζsP)
    #     randn!(rnormP)  # before input gaussian noise
    #     ζsP .= 0
    #     #logσ_ζP = zero(ϕqPc.logσ_ζP) # cretes a view rather than copy
    #     logσ_ζP = zero(ϕqPc.logσ_ζP)
    #     CP.sample_ζsP!(ζsP, logσ_ζP, rnormP, ϕqPc)
    #     mean(ζsP; dims=2)
    #     ζsP1 = copy(ζsP)

    #     # Enzyme result via the mutating routine (2-D: n_θP * n_MC × n_in)
    #     dζsP = zero(ζsP) .+ one(eltype(ζsP))
    #     dlogσ_ζP = zero(logσ_ζP) .+ one(eltype(ζsP))
    #     dϕqc = zero(ϕqPc) 

    #     randn!(dϕqc) # test that is zerod inside pullback
    #     dζsP_ = copy(dζsP)
    #     rnormP_ = copy(rnormP)
    #     logσ_ζP_ = copy(logσ_ζP)
    #     dlogσ_ζP_ = copy(dlogσ_ζP)
    #     #CP.pullback_sample_ζsP!(dϕqc, dζsP, dlogσ_ζP, rnormP, logσ_ζP, ϕqPc) # needs rnormP to be noise
    #     CP.pullback_sample_ζsP!(dϕqc, dζsP, dlogσ_ζP, ζsP, logσ_ζP, rnormP, ϕqPc)
    #     @test ζsP == ζsP1 # same forward result
    #     @test rnormP == rnormP_
    #     @test dζsP == dζsP_
    #     @test dlogσ_ζP == dlogσ_ζP_
    #     @test logσ_ζP == logσ_ζP_
    #     # without correlation
    #     #@test all(dϕqc[Val(:μζP)] .== n_MC)
    #     # #@test dϕqc[Val(:logσ_ζP)] ≈ vec(sum(rnormP; dims=2)) # 
    #     dϕqc_comb = copy(dϕqc)

    #     randn!(ζsP)  # test initial not relevant
    #     pb_sample_ζsP = CP.primal_pullback_sample_ζsP!(ζsP, logσ_ζP, rnormP, ϕqPc)
    #     @test ζsP == ζsP1 # same forward result
    #     @test rnormP ≈ rnormP_# computed the forward pass
    #     @test logσ_ζP == logσ_ζP_
    #     dϕqc .= 0.1 # test initial value not relevant
    #     #dϕqc .= 0.01 # should not influence results
    #     pb_sample_ζsP(dϕqc, dζsP, dlogσ_ζP)    
    #     #pb_sample_ζsP(rnormP, logσ_ζP)
    #     @test rnormP ≈ rnormP_  # did not modify
    #     @test logσ_ζP == logσ_ζP_ # not modified
    #     @test dlogσ_ζP == dlogσ_ζP_ # not modified
    #     @test dζsP == dζsP_
    #     #hcat(dϕqc, dϕqc_comb)
    #     @test CA.getdata(dϕqc) ≈ CA.getdata(dϕqc_comb)
    #     #
    #     # test another pullback
    #     #dζsP .= dζsP * eltype(dζsP)(2)
    #     pb_sample_ζsP(dϕqc, dζsP, dlogσ_ζP)    
    #     @test CA.getdata(dϕqc) ≈ CA.getdata(dϕqc_comb)
    #     #
    #     # @usingany BenchmarkTools
    #     # @benchmark pb_sample_ζsP(dϕqc, dζsP, dlogσ_ζP)    
end

# to be differentiated, return only first entry of result
function _ftmp2(h0, ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix) 
    CP.neg_elbo_sites!(h0, CP.NegElbo(), ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix)[1]    
end
function _ftmp_point(h0, ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix) 
    CP.neg_elbo_sites!(h0, CP.NegLogDensity(), ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix)[1]    
end

function grad_neg_elbo_sites_enzyme() # differentiate entire neg_elbo_sites by enzyme
    # do not use DiffCache here for helpers_indiv
    h0p = CP.prepare_elbo_helpers(approx_spec, ϕg, ϕqP; 
        n_θP, n_θM, n_indiv_batch, n_MC, n_cov, n_covP = n_covP0, n_M, cor_ends, n_obs,
        use_diff_cache = Val(false))
    # and store results to compare to hand-crafted mixed AD
    dh0p = Enzyme.make_zero(h0p)
    @test dh0p !== h0p # real copy rather than reference
    #    
    indiv_args = indiv_args1
    ϕ = (;ϕg=ϕgv, ϕqP, ϕqI)
    dϕ = map(zero, ϕ)
    sample_args = (;
        approx, g, is_testmode = false, pbm_covar_indices = nothing, intϕqP, intϕqI, cor_ends, 
        transP, transM, n_indiv_train = n_indiv_batch)
    #
    rng1 = StableRNG(1234)
    CP.randnPM!(rng1, rnormPM)
    randn!(rng1, ϕ.ϕg)
    randn!(rng1, indiv_args.xM)
    primal_enz = tmp = _ftmp2(h0p, ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix)
    Enzyme.make_zero!(dϕ)
    Enzyme.make_zero!(dh0p)
    Enzyme.autodiff(
            Enzyme.set_runtime_activity(Enzyme.Reverse) ,
            _ftmp2,
            Enzyme.Active,
            Enzyme.Duplicated(h0p, dh0p),
            Enzyme.Duplicated(ϕ, dϕ),
            Enzyme.DuplicatedNoNeed(rnormPM, Enzyme.make_zero(rnormPM)),
            Enzyme.Const(sample_args),
            Enzyme.Const(indiv_args),
            Enzyme.Const(nljoint_args_fix),
        )   
    () -> begin
        @test dϕg0_enz ≈ dϕ.ϕg
        @test dϕqP0_enz ≈ dϕ.ϕqP
        @test dϕqI0_enz ≈ dϕ.ϕqI
        hcat(dϕg0_enz, dϕ.ϕg)
    end
    dϕg0_enz = copy(dϕ.ϕg)
    dϕqP0_enz = copy(dϕ.ϕqP)
    dϕqI0_enz = copy(dϕ.ϕqI)
    () -> begin
        #@usingany JLD2
        #fname = "intermediate/test_enzyme_dphi0.jld2"
        fname = "intermediate/test_enzymeT_dphi0.jld2"
        mkpath("intermediate")
        JLD2.jldsave(fname, false, IOStream; primal_enz, dϕg0_enz, dϕqP0_enz, dϕqI0_enz)
        primal_enz, dϕg0_enz, dϕqP0_enz, dϕqI0_enz = JLD2.load(fname, 
            "primal_enz", "dϕg0_enz", "dϕqP0_enz", "dϕqI0_enz");
    end

    h2p = CP.prepare_elbo_helpers(approx_spec, ϕg2, ϕqP; 
        n_θP, n_θM, n_indiv_batch, n_MC, n_cov, n_covP = n_covP2, n_M, cor_ends, n_obs,
        use_diff_cache = Val(false))
    dh2p = Enzyme.make_zero(h2p)
    indiv_args = indiv_args1
    ϕ2 = (;ϕg=ϕg2v, ϕqP, ϕqI)
    dϕ2 = map(zero, ϕ2)
    sample_args2 = (;
        approx, g=g2, is_testmode = false, pbm_covar_indices = pbm_covar_indices2, intϕqP, intϕqI, cor_ends, 
        transP, transM, n_indiv_train = n_indiv_batch)
    #
    rng1 = StableRNG(1234)
    CP.randnPM!(rng1, rnormPM)
    randn!(rng1, ϕ2.ϕg)
    randn!(rng1, indiv_args.xM)
    primal2_enz = _ftmp2(h2p, ϕ2, rnormPM, sample_args2, indiv_args, nljoint_args_fix)
    Enzyme.make_zero!(dϕ2)
    Enzyme.make_zero!(dh2p)
    Enzyme.autodiff(
            Enzyme.set_runtime_activity(Enzyme.Reverse) ,
            _ftmp2,
            Enzyme.Active,
            Enzyme.Duplicated(h2p, dh2p),
            Enzyme.Duplicated(ϕ2, dϕ2),
            Enzyme.DuplicatedNoNeed(rnormPM, Enzyme.make_zero(rnormPM)),
            Enzyme.Const(sample_args2),
            Enzyme.Const(indiv_args),
            Enzyme.Const(nljoint_args_fix),
        )   
    () -> begin
        @test primal2_enz ≈ primal2_enz
        @test dϕg2_enz ≈ dϕ2.ϕg
        @test dϕqP2_enz ≈ dϕ2.ϕqP  atol=0.001
        @test dϕqI2_enz ≈ dϕ2.ϕqI
        hcat(dϕg2_enz, dϕ2.ϕg)
        hcat(dϕqP2_enz, dϕ2.ϕqP)
    end
    dϕg2_enz = copy(dϕ2.ϕg)
    dϕqP2_enz = copy(dϕ2.ϕqP)
    dϕqI2_enz = copy(dϕ2.ϕqI)
    () -> begin
        #fname = "intermediate/test_enzyme_dphi2.jld2"
        fname = "intermediate/test_enzymeT_dphi2.jld2"
        mkpath("intermediate")
        JLD2.jldsave(fname, false, IOStream; primal2_enz, dϕg2_enz, dϕqP2_enz, dϕqI2_enz)
        primal2_enz, dϕg2_enz, dϕqP2_enz, dϕqI2_enz = JLD2.load(fname, 
            "primal2_enz", "dϕg2_enz", "dϕqP2_enz", "dϕqI2_enz");
    end
end

function grad_neg_elbo_sites_enzymeM() # differentiate entire neg_elbo_sites by enzyme
    # do not use DiffCache here for helpers_indiv
    h0p = CP.prepare_elbo_helpers(approxM_spec, ϕgM, ϕqP; 
        n_θP, n_θM, n_indiv_batch, n_MC, n_cov, n_covP = n_covP0, 
        n_M = n_θM,     # with approxM_spec no additional output
        cor_ends, n_obs,
        use_diff_cache = Val(false))
    # and store results to compare to hand-crafted mixed AD
    dh0p = Enzyme.make_zero(h0p)
    @test dh0p !== h0p # real copy rather than reference
    #    
    indiv_args = indiv_args1

    ϕ = (;ϕg=ϕgvM, ϕqP, ϕqI = CA.getdata(ϕqIcM))
    dϕ = map(zero, ϕ)
    sample_args = (;
        approx = approxM, g=gM, is_testmode = false, pbm_covar_indices = nothing, intϕqP, intϕqI=intϕqIM, cor_ends, 
        transP, transM, n_indiv_train = n_indiv_batch)
    #
    rng1 = StableRNG(1234)
    CP.randnPM!(rng1, rnormPM)
    randn!(rng1, ϕ.ϕg)
    randn!(rng1, indiv_args.xM)
    primal_enz = tmp = _ftmp2(h0p, ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix)
    Enzyme.make_zero!(dϕ)
    Enzyme.make_zero!(dh0p)
    Enzyme.autodiff(
            Enzyme.set_runtime_activity(Enzyme.Reverse) ,
            _ftmp2,
            Enzyme.Active,
            Enzyme.Duplicated(h0p, dh0p),
            Enzyme.Duplicated(ϕ, dϕ),
            Enzyme.DuplicatedNoNeed(rnormPM, Enzyme.make_zero(rnormPM)),
            Enzyme.Const(sample_args),
            Enzyme.Const(indiv_args),
            Enzyme.Const(nljoint_args_fix),
        )   
    () -> begin
        @test dϕg0_enz ≈ dϕ.ϕg
        @test dϕqP0_enz ≈ dϕ.ϕqP
        @test dϕqI0_enz ≈ dϕ.ϕqI
        hcat(dϕg0_enz, dϕ.ϕg)
    end
    dϕg0_enz = copy(dϕ.ϕg)
    dϕqP0_enz = copy(dϕ.ϕqP)
    dϕqI0_enz = copy(dϕ.ϕqI)
    () -> begin
        #@usingany JLD2
        #fname = "intermediate/test_enzyme_dphi0.jld2"
        #fname = "intermediate/test_enzymeT_dphi0.jld2"
        fname = "intermediate/test_enzymeM_dphi0.jld2"
        mkpath("intermediate")
        JLD2.jldsave(fname, false, IOStream; primal_enz, dϕg0_enz, dϕqP0_enz, dϕqI0_enz)
        primal_enz, dϕg0_enz, dϕqP0_enz, dϕqI0_enz = JLD2.load(fname, 
            "primal_enz", "dϕg0_enz", "dϕqP0_enz", "dϕqI0_enz");
    end

    h2p = CP.prepare_elbo_helpers(approxM_spec, ϕg2M, ϕqP; 
        n_θP, n_θM, n_indiv_batch, n_MC, n_cov, n_covP = n_covP2, 
        n_M = n_θM,     # with approxM_spec no additional output
        cor_ends, n_obs,
        use_diff_cache = Val(false))
    dh2p = Enzyme.make_zero(h2p)
    indiv_args = indiv_args1
    ϕ2 = (;ϕg=ϕg2v, ϕqP, ϕqI = CA.getdata(ϕqIcM))
    dϕ2 = map(zero, ϕ2)
    sample_args2 = (;
        approx=approxM, g=g2M, is_testmode = false, pbm_covar_indices = pbm_covar_indices2, 
        intϕqP, intϕqI = intϕqIM, cor_ends, 
        transP, transM, n_indiv_train = n_indiv_batch)
    #
    rng1 = StableRNG(1234)
    CP.randnPM!(rng1, rnormPM)
    randn!(rng1, ϕ2.ϕg)
    randn!(rng1, indiv_args.xM)
    primal2_enz = _ftmp2(h2p, ϕ2, rnormPM, sample_args2, indiv_args, nljoint_args_fix)
    Enzyme.make_zero!(dϕ2)
    Enzyme.make_zero!(dh2p)
    Enzyme.autodiff(
            Enzyme.set_runtime_activity(Enzyme.Reverse) ,
            _ftmp2,
            Enzyme.Active,
            Enzyme.Duplicated(h2p, dh2p),
            Enzyme.Duplicated(ϕ2, dϕ2),
            Enzyme.DuplicatedNoNeed(rnormPM, Enzyme.make_zero(rnormPM)),
            Enzyme.Const(sample_args2),
            Enzyme.Const(indiv_args),
            Enzyme.Const(nljoint_args_fix),
        )   
    () -> begin
        @test primal2_enz ≈ primal2_enz
        @test dϕg2_enz ≈ dϕ2.ϕg
        @test dϕqP2_enz ≈ dϕ2.ϕqP  atol=0.001
        @test dϕqI2_enz ≈ dϕ2.ϕqI
        hcat(dϕg2_enz, dϕ2.ϕg)
        hcat(dϕqP2_enz, dϕ2.ϕqP)
    end
    dϕg2_enz = copy(dϕ2.ϕg)
    dϕqP2_enz = copy(dϕ2.ϕqP)
    dϕqI2_enz = copy(dϕ2.ϕqI)
    () -> begin
        #fname = "intermediate/test_enzyme_dphi2.jld2"
        #fname = "intermediate/test_enzymeT_dphi2.jld2"
        fname = "intermediate/test_enzymeM_dphi2.jld2"
        mkpath("intermediate")
        JLD2.jldsave(fname, false, IOStream; primal2_enz, dϕg2_enz, dϕqP2_enz, dϕqI2_enz)
        primal2_enz, dϕg2_enz, dϕqP2_enz, dϕqI2_enz = JLD2.load(fname, 
            "primal2_enz", "dϕg2_enz", "dϕqP2_enz", "dϕqI2_enz");
    end
end

function grad_neg_elbo_sites_enzyme_scaled() 
    # now with approxS and respective arguments
    is_testmode = false
    indiv_args = indiv_args1
    ϕ2S = (;ϕg=ϕg2v, ϕqP, ϕqI=CA.getdata(ϕqIcS))
    dϕ2S = map(zero, ϕ2S)
    sample_args2S = (; 
        approx=approxS, g=g2, is_testmode, pbm_covar_indices = pbm_covar_indices2, 
        intϕqP, intϕqI=intϕqIS, cor_ends, 
        transP, transM, n_indiv_train = n_indiv_batch)
    h2Sp = CP.prepare_elbo_helpers(sample_args2S.approx, ϕg2, ϕqP; 
        n_θP, n_θM, n_indiv_batch, n_MC, n_cov, n_covP = n_covP2, n_M, cor_ends, n_obs, 
        use_diff_cache = Val(false))
    dh2Sp = Enzyme.make_zero(h2Sp)
    h2Sp_point = CP.prepare_elbo_helpers(sample_args2S.approx, ϕg2, ϕqP; 
        n_θP, n_θM, n_indiv_batch, n_MC=1, n_cov, n_covP = n_covP2, n_M, cor_ends, n_obs, 
        use_diff_cache = Val(false))
    dh2Sp_point = Enzyme.make_zero(h2Sp_point)
    #
    rng1 = StableRNG(1234)
    CP.randnPM!(rng1, rnormPM)
    randn!(rng1, ϕ2S.ϕg)
    randn!(rng1, indiv_args.xM)
    primal_enz2S = tmp = _ftmp2(h2Sp, ϕ2S, rnormPM, sample_args2S, indiv_args, nljoint_args_fix)
    Enzyme.make_zero!(dϕ2S)
    Enzyme.make_zero!(dh2Sp)
    Enzyme.autodiff(
            Enzyme.set_runtime_activity(Enzyme.Reverse) ,
            _ftmp2,
            Enzyme.Active,
            Enzyme.Duplicated(h2Sp, dh2Sp),
            Enzyme.Duplicated(ϕ2S, dϕ2S),
            Enzyme.DuplicatedNoNeed(rnormPM, Enzyme.make_zero(rnormPM)),
            Enzyme.Const(sample_args2S),
            Enzyme.Const(indiv_args),
            Enzyme.Const(nljoint_args_fix),
        )   
    () -> begin
        @test dϕg2S_enz ≈ dϕ2S.ϕg atol = 0.03
        @test dϕqP2S_enz ≈ dϕ2S.ϕqP atol = 0.03
        @test dϕqI2S_enz ≈ dϕ2S.ϕqI atol = 0.03
        hcat(dϕg2S_enz, dϕ2S.ϕg)
    end
    dϕg2S_enz = copy(dϕ2S.ϕg)
    dϕqP2S_enz = copy(dϕ2S.ϕqP)
    dϕqI2S_enz = copy(dϕ2S.ϕqI)
    () -> begin
        #fname = "intermediate/test_enzyme_dphi2.jld2"
        fname = "intermediate/test_enzymeS_dphi2.jld2"
        mkpath("intermediate")
        JLD2.jldsave(fname, false, IOStream; primal_enz2S, dϕg2S_enz, dϕqP2S_enz, dϕqI2S_enz)
        primal_enz2S, dϕg2S_enz, dϕqP2S_enz, dϕqI2S_enz = JLD2.load(fname, 
            "primal_enz2S", "dϕg2S_enz", "dϕqP2S_enz", "dϕqI2S_enz");
    end
    #
    rng1 = StableRNG(1234)
    CP.randnPM!(rng1, rnormPM_point)
    randn!(rng1, ϕ2S.ϕg)
    randn!(rng1, indiv_args.xM)
    primal_enz2S_point = tmp = _ftmp_point(h2Sp_point, ϕ2S, rnormPM_point, sample_args2S, indiv_args, nljoint_args_fix)
    dϕ2S_point = CP.map_leaves_nt(copy, dϕ2S)
    Enzyme.make_zero!(dϕ2S_point)
    Enzyme.make_zero!(dh2Sp_point)
    Enzyme.autodiff(
            Enzyme.set_runtime_activity(Enzyme.Reverse) ,
            _ftmp_point,
            Enzyme.Active,
            Enzyme.Duplicated(h2Sp_point, dh2Sp_point),
            Enzyme.Duplicated(ϕ2S, dϕ2S_point),
            Enzyme.DuplicatedNoNeed(rnormPM_point, Enzyme.make_zero(rnormPM_point)),
            Enzyme.Const(sample_args2S),
            Enzyme.Const(indiv_args),
            Enzyme.Const(nljoint_args_fix),
        )   
    dϕg2S_point_enz = copy(dϕ2S_point.ϕg)
    dϕqP2S_point_enz = copy(dϕ2S_point.ϕqP)
    dϕqI2S_point_enz = copy(dϕ2S_point.ϕqI)
    () -> begin
        fname = "intermediate/test_enzymeS_dphi2_point.jld2"
        mkpath("intermediate")
        JLD2.jldsave(fname, false, IOStream; primal_enz2S_point, dϕg2S_point_enz, dϕqP2S_point_enz, dϕqI2S_point_enz)
        primal_enz2S_point, dϕg2S_point_enz, dϕqP2S_point_enz, dϕqI2S_point_enz = JLD2.load(fname, 
            "primal_enz2S_point", "dϕg2S_point_enz", "dϕqP2S_point_enz", "dϕqI2S_point_enz");
    end
end

function tmp_reference_revision()
    #@usingany ReferenceRevision
    ref = open_process(rev="origin/sitepar", path="tmp/ref", use=[:Revise, :ShareAdd])
    ref.eval(:(Pkg.activate("tmp/ref/test"))) 
    #ref.eval(:(Pkg.instantiate()))
    #ref.Pkg.project().path
    ref.eval(:(using HybridVariationalInference))
    ref.eval(:(import HybridVariationalInference as HVI))
    ref.eval(:(using Lux)) # to deserialize objects 
    ref.eval(:(using SharedArrays)) # to deserialize objects 
    #ref.eval(:(@usingany Infiltrator)) # not output during infiltrat in revision
    tmp = ref.HVI.test3(3)
    ref.Revise.retry() # after every change of source file
    gradv, gradh0v = ref.HVI.grad_neg_elbo_sites(
        h0, 
        (;), 
        approx,
        rnormPM,
        ϕgv, ϕqP, ϕqI, g, nothing; #pbm_covar_indices2;
        i_sites_train = 1:n_indiv_batch,     
        intϕqP, intϕqI,
        xM,
        cor_ends,
        transP, transM, 
        is_testmode = false,
        )    
    close(ref)

    map(k -> k => gradv[k] ≈ grad0[k], keys(grad0))
    hcat(gradv.ϕqI, grad0.ϕqI)
end

@testset "grad_neg_elbo_sites" begin
    ϕqIc = intϕqI(ϕqI)
    ϕqPc = intϕqP(ϕqP)
    is_testmode = false
    n_threads_proc = min(Threads.nthreads(), 4)
    n_workers = Distributed.nworkers() * n_threads_proc
    basesize = n_indiv_batch ÷ Distributed.nworkers()
    distributedEx = Transducers.DistributedEx(;basesize, 
        threads_basesize = Int(ceil(basesize / n_threads_proc))) 
    #
    rng1 = StableRNG(1234)
    CP.randnPM!(rng1, rnormPM)
    randn!(rng1, ϕgv)
    randn!(rng1, xM)
    indiv_args = indiv_args1
    ϕ = (;ϕg=ϕgv, ϕqP, ϕqI)
    sample_args = (;
        approx, g, is_testmode, pbm_covar_indices = nothing, intϕqP, intϕqI, cor_ends, 
        transP, transM, n_indiv_train = n_indiv_batch)
    primal = CP.neg_elbo_sites!(h0, CP.NegElbo(), ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix)
    grad0, gradh0 = CP.grad_neg_elbo_sites(
        h0, (;), CP.NegElbo(), ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix; n_MC_val);
    grad0_, gradh0_ = CP.grad_neg_elbo_sites( # test deterministic result and distributed
        h0, (;), CP.NegElbo(), ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix; n_MC_val,
        executor = distributedEx );    
    @test all(map(≈, grad0_,  grad0))
    # # if we saved Enzyme results earlier, compare to them
    if isfile("intermediate/test_enzymeT_dphi0.jld2")
        primal_enz, dϕg0_enz, dϕqP0_enz, dϕqI0_enz = JLD2.load(
            "intermediate/test_enzymeT_dphi0.jld2", 
            "primal_enz", "dϕg0_enz", "dϕqP0_enz", "dϕqI0_enz");
        @test primal_enz ≈ primal[1]
        @test dϕg0_enz ≈ grad0.ϕg
        @test dϕqI0_enz ≈ grad0.ϕqI
        @test dϕqP0_enz ≈ grad0.ϕqP
        #hcat(dϕqI0_enz, CA.getdata(grad0.ϕqI))
        #hcat(dϕqP0_enz, CA.getdata(grad0.ϕqP))
        #hcat(dϕg0_enz, CA.getdata(grad0.ϕg))
        #dϕqP0_enz - CA.getdata(grad0.dϕqP)
    end
    #
    # pointloss
    grad_point, gradh0_point = CP.grad_neg_elbo_sites(
        h0_point, (;), CP.NegLogDensity(), ϕ, rnormPM, sample_args, indiv_args, nljoint_args_fix1; n_MC_val)
    @test all(grad_point.ϕqP.μζP .!= zero(eltype(grad_point.ϕqP)))
    @test all(grad_point.ϕqP.logσ_ζP .== zero(eltype(grad_point.ϕqP)))
    @test all(grad_point.ϕqP.ρsP .== zero(eltype(grad_point.ϕqP)))
    @test all(grad_point.ϕqI.logσ_ζM .== zero(eltype(grad_point.ϕqI)))
    @test all(grad_point.ϕqI.ρsM .== zero(eltype(grad_point.ϕqI)))
    #
    #
    #---------------- matrix mode with population covariates
    ϕ2 = (;ϕ..., ϕg=ϕg2v)
    sample_args2 = (;sample_args..., g=g2, pbm_covar_indices = pbm_covar_indices2)
    rng1 = StableRNG(1234)
    CP.randnPM!(rng1, rnormPM)
    randn!(rng1, ϕ2.ϕg)
    randn!(rng1, indiv_args.xM)
    primal2 = CP.neg_elbo_sites!(h2, CP.NegElbo(), ϕ2, rnormPM, sample_args2, indiv_args, nljoint_args_fix)[1]
    grad0, gradh2 = CP.grad_neg_elbo_sites(h2, (;), CP.NegElbo(), ϕ2, rnormPM, sample_args2, indiv_args, nljoint_args_fix; n_MC_val)
    grad0_, gradh2_ = CP.grad_neg_elbo_sites(h2, (;), CP.NegElbo(), ϕ2, rnormPM, sample_args2, indiv_args, nljoint_args_fix; n_MC_val,
        executor = distributedEx,)    
    @test all(map(≈, grad0_,  grad0))
    # if we saved Enzyme results earlier, compare to them
    if isfile("intermediate/test_enzymeT_dphi2.jld2")
        primal2_enz, dϕg2_enz, dϕqP2_enz, dϕqI2_enz = JLD2.load(
            "intermediate/test_enzymeT_dphi2.jld2", 
            "primal2_enz", "dϕg2_enz", "dϕqP2_enz", "dϕqI2_enz");
        @test primal2_enz ≈ primal2[1]
        @test dϕg2_enz ≈ grad0.ϕg
        @test dϕqI2_enz ≈ grad0.ϕqI
        @test dϕqP2_enz ≈ grad0.ϕqP atol = 0.001
        #hcat(dϕqP2_enz, grad0.dϕqP)
    end
    grad_point, gradh2_point = CP.grad_neg_elbo_sites(
        h2_point, (;), CP.NegLogDensity(), ϕ2, rnormPM, sample_args2, indiv_args, nljoint_args_fix1; n_MC_val)
    @test all(grad_point.ϕqP.μζP .!= zero(eltype(grad_point.ϕqP)))
    @test all(grad_point.ϕqP.logσ_ζP .== zero(eltype(grad_point.ϕqP)))
    @test all(grad_point.ϕqP.ρsP .== zero(eltype(grad_point.ϕqP)))
    @test all(grad_point.ϕqI.logσ_ζM .== zero(eltype(grad_point.ϕqI)))
    @test all(grad_point.ϕqI.ρsM .== zero(eltype(grad_point.ϕqI)))

    #---------------- approxM with non-empty h.sample_buffers and MenaScaling
    ϕ2M = (;ϕ2..., ϕqI=CA.getdata(ϕqIcM))
    sample_args2M = (;sample_args2..., approx=approxM, g=g2M, intϕqI=intϕqIM)
    nljoint_args_fix2M = (; nljoint_args_fix..., f! = pbm_col)
    rng1 = StableRNG(1234)
    CP.randnPM!(rng1, rnormPM)
    randn!(rng1, ϕ2M.ϕg)
    randn!(rng1, indiv_args.xM)
    @assert size(h2M.ζsP) == size(rnormPM.P)
    primal2M = CP.neg_elbo_sites!(h2M, CP.NegElbo(), ϕ2M, rnormPM, sample_args2M, indiv_args, nljoint_args_fix2M)
    grad0, gradh2M = CP.grad_neg_elbo_sites(
        h2M, (;), CP.NegElbo(), ϕ2M, rnormPM, sample_args2M, indiv_args, nljoint_args_fix2M; n_MC_val, 
        executor = distributedEx,
    )   
    if isfile("intermediate/test_enzymeM_dphi2.jld2")
        primal2_enz, dϕg2_enz, dϕqP2_enz, dϕqI2_enz = JLD2.load(
            "intermediate/test_enzymeM_dphi2.jld2", 
            "primal2_enz", "dϕg2_enz", "dϕqP2_enz", "dϕqI2_enz");
        @test primal2_enz ≈ primal2M[1]
        @test dϕg2_enz ≈ grad0.ϕg
        @test dϕqI2_enz ≈ grad0.ϕqI atol=0.01
        @test dϕqP2_enz ≈ grad0.ϕqP atol=0.01
        #hcat(dϕqP2_enz, grad0.dϕqP)
        #hcat(dϕqI2S_enz, grad0.dϕqI)
    end

    #---------------- approxS with non-empty h.sample_buffers and scaling
    # and using eachcol in PBM function
    ϕ2S = (;ϕ2..., ϕqI=CA.getdata(ϕqIcS))
    sample_args2S = (;sample_args2..., approx=approxS, intϕqI=intϕqIS)
    #nljoint_args_fix2S = nljoint_args_fix =(; f! = pbm_col)
    nljoint_args_fix2S = (; nljoint_args_fix..., f! = pbm_col)
    # h2Sp = CP.prepare_elbo_helpers(sample_args2S.approx, ϕg2, ϕqP; 
    #     n_θP, n_θM, n_site, n_MC, n_cov, n_covP = n_covP2, n_M, cor_ends, use_diff_cache = Val(false))
    rng1 = StableRNG(1234)
    CP.randnPM!(rng1, rnormPM)
    randn!(rng1, ϕ2S.ϕg)
    randn!(rng1, indiv_args.xM)
    @assert size(h2S.ζsP) == size(rnormPM.P)
    primal2S = CP.neg_elbo_sites!(h2S, CP.NegElbo(), ϕ2S, rnormPM, sample_args2S, indiv_args, nljoint_args_fix2S)
    grad0, gradh2S = CP.grad_neg_elbo_sites(
        h2S, (;), CP.NegElbo(), ϕ2S, rnormPM, sample_args2S, indiv_args, nljoint_args_fix2S; n_MC_val, 
        executor = distributedEx,
    )   
    if isfile("intermediate/test_enzymeS_dphi2.jld2")
        primal_enz2S, dϕg2S_enz, dϕqP2S_enz, dϕqI2S_enz = JLD2.load(
            "intermediate/test_enzymeS_dphi2.jld2", 
            "primal_enz2S", "dϕg2S_enz", "dϕqP2S_enz", "dϕqI2S_enz");
        @test primal_enz2S ≈ primal2S[1]
        @test dϕg2S_enz ≈ grad0.ϕg
        @test dϕqI2S_enz ≈ grad0.ϕqI atol=0.01
        @test dϕqP2S_enz ≈ grad0.ϕqP atol=0.01
        #hcat(dϕqP2_enz, grad0.dϕqP)
        #hcat(dϕqI2S_enz, grad0.dϕqI)
    end
    #
    ϕ2S_point = map(copy, ϕ2S)
    rng1 = StableRNG(1234)
    CP.randnPM!(rng1, rnormPM_point)
    randn!(rng1, ϕ2S_point.ϕg)
    randn!(rng1, indiv_args.xM)
    args_fix1 = (; nljoint_args_fix2S..., f! = get_PBModelApplicator(nljoint_args_fix2S.f!; n_MC_val= Val(1)))
    primal2S_point = CP.neg_elbo_sites!(h2S_point, CP.NegLogDensity(), ϕ2S_point, rnormPM_point, sample_args2S, indiv_args, args_fix1)
    grad_point, gradh2S_point = CP.grad_neg_elbo_sites(
        h2S_point, (;), CP.NegLogDensity(), ϕ2S_point, rnormPM_point, sample_args2S, indiv_args, args_fix1; n_MC_val, 
        executor = distributedEx,
    )   
    if isfile("intermediate/test_enzymeS_dphi2_point.jld2")
        primal_enz2S_point, dϕg2S_point_enz, dϕqP2S_point_enz, dϕqI2S_point_enz = JLD2.load(
            "intermediate/test_enzymeS_dphi2_point.jld2", 
            "primal_enz2S_point", "dϕg2S_point_enz", "dϕqP2S_point_enz", "dϕqI2S_point_enz");
        @test primal_enz2S_point ≈ primal2S_point[1]
        @test dϕg2S_point_enz ≈ grad_point.ϕg atol=0.03
        @test dϕqI2S_point_enz ≈ grad_point.ϕqI atol=0.01
        @test dϕqP2S_point_enz ≈ grad_point.ϕqP atol=0.01
        #hcat(dϕqP2_enz, grad0.dϕqP)
        #hcat(dϕqI2S_enz, grad0.dϕqI)
    end

    function loop_grad_neg_elbo_sites(
        n, h2S, gradh2S, loss_mode, ϕ2S, rnormPM, sample_args2S, indiv_args, nljoint_args_fix)
        for _ in 1:n
            @noinline CP.grad_neg_elbo_sites(
                h2S, gradh2S, loss_mode, ϕ2S, rnormPM, sample_args2S, indiv_args, nljoint_args_fix; n_MC_val)
        end
        nothing
    end
    function alloc_grad_neg_elbo_sites(h2S, gradh2S, loss_mode, ϕ2S, rnormPM, sample_args2S, indiv_args, nljoint_args_fix)
        # avoid global variables -> pass them through function
        loop_grad_neg_elbo_sites(1, h2S, gradh2S, loss_mode, ϕ2S, rnormPM, sample_args2S, indiv_args, nljoint_args_fix)
        #@profview_allocs loop_grad_neg_elbo_sites(1_000,h2S, gradh2S, loss_mode, ϕ2S, rnormPM, sample_args2S, indiv_args, nljoint_args_fix)
        @test (@allocated loop_grad_neg_elbo_sites(100,h2S, gradh2S, loss_mode, ϕ2S, rnormPM, sample_args2S, indiv_args, nljoint_args_fix)) <= 3_264_000 #3_260_800
    end
    alloc_grad_neg_elbo_sites(h2S, gradh2S, CP.NegElbo(), ϕ2S, rnormPM, sample_args2S, indiv_args, nljoint_args_fix2S)
    #_i_sites_train = 1:n_site    
    #@usingany BenchmarkTools
    #@benchmark CP.grad_neg_elbo_sites($h2, $gradh2, $rnormPM, $ϕg2v, $ϕqP, $ϕqI, $g2, $pbm_covar_indices2; i_sites_train = _i_sites_train, intϕqP=$intϕqP, intϕqI=$intϕqI, xM=$xM, is_testmode = false)
    alloc_grad_neg_elbo_sites(h2S_point, gradh2S_point, CP.NegLogDensity(), ϕ2S, rnormPM, sample_args2S, indiv_args, args_fix1)
end

@testset "fix_ϕms_μ! NegElboFixϕgμI" begin
    λ = 2.0
    n_indiv_train = 3 * n_indiv_batch
    i_indiv = n_indiv_batch .+ (1:n_indiv_batch) # second batch of training sites
    # site-specific fixed values: columns correspond to training sites
    ζms_fix = fill(NaN, n_θM, n_indiv_train)
    ζms_fix[2,:] .= 0.01 .* (1:n_indiv_train)
    loss_mode = NegElboFixϕgμI(ζms_fix; λ)
    @test loss_mode.i_fix == [2]
    ζms_mixed = copy(ζms_fix)
    ζms_mixed[3, 2:end] .= 0.1 # row 3 NaN only at first site
    @test_throws AssertionError NegElboFixϕgμI(ζms_mixed)
    # matrix and array with MC samples
    for ϕms0 in (randn(n_M, n_indiv_batch), randn(n_M, n_MC, n_indiv_batch))
        nd = ndims(ϕms0)
        ζ2 = reshape(ζms_fix[2, i_indiv], ntuple(_ -> 1, nd-1)..., :) # broadcast across MC
        ϕms = copy(ϕms0)
        ∂ϕms = zero(ϕms)
        penalty = CP.fix_ϕms_μ!(ϕms, loss_mode, n_indiv_train, i_indiv, ∂ϕms)
        n_MCi = nd == 2 ? 1 : n_MC
        w = λ * n_indiv_train / (n_indiv_batch * n_MCi)
        ϕ2_0 = selectdim(ϕms0, 1, 2:2)
        @test selectdim(ϕms, 1, 2:2) == ζ2 .+ zero(ϕ2_0)
        @test selectdim(ϕms, 1, [1, 3, 4]) == selectdim(ϕms0, 1, [1, 3, 4])
        @test penalty ≈ w / 2 * sum(abs2, ϕ2_0 .- ζ2)
        @test selectdim(∂ϕms, 1, 2:2) ≈ w .* (ϕ2_0 .- ζ2)
        @test all(iszero, selectdim(∂ϕms, 1, [1, 3, 4]))
        # sites with index zero, e.g. test sites, are not modified
        ϕms = copy(ϕms0)
        i_indiv_test = zeros(n_indiv_batch)
        @test CP.fix_ϕms_μ!(ϕms, loss_mode, n_indiv_train, i_indiv_test) == 0
        @test ϕms == ϕms0
        # other loss modes do not modify
        @test CP.fix_ϕms_μ!(ϕms, NegLogDensity(), n_indiv_train, i_indiv) == 0
        @test CP.fix_ϕms_μ!(ϕms, NegElbo(), n_indiv_train, i_indiv) == 0
        @test CP.fix_ϕms_μ!(ϕms, NegElboFixϕgμI(), n_indiv_train, i_indiv) == 0
        @test ϕms == ϕms0
    end
    # fixing a component beyond n_M is an error
    ζms_beyond = fill(NaN, n_M + 1, n_indiv_train)
    ζms_beyond[end, :] .= 0.5
    @test_throws AssertionError CP.fix_ϕms_μ!(randn(n_M, n_indiv_batch), 
        NegElboFixϕgμI(ζms_beyond), n_indiv_train, i_indiv)
end

@testset "grad_neg_elbo_sites NegElboFixϕgμI" begin
    # MeanUniScaling: ϕm = (μζM..., scaling)
    ϕS = (;ϕg = copy(ϕgv), ϕqP, ϕqI = CA.getdata(ϕqIcS))
    n_indiv_train = 2 * n_indiv_batch
    sample_argsS = (;
        approx = approxS, g, is_testmode = false, pbm_covar_indices = nothing, 
        intϕqP, intϕqI = intϕqIS, cor_ends, transP, transM, n_indiv_train)
    nljoint_args_fixS = (; nljoint_args_fix..., f! = pbm_col)
    indiv_args = indiv_args1
    rng1 = StableRNG(1234)
    CP.randnPM!(rng1, rnormPM)
    randn!(rng1, ϕS.ϕg)
    fprimal = loss_mode -> CP.neg_elbo_sites!(
        h0S, loss_mode, ϕS, rnormPM, sample_argsS, indiv_args, nljoint_args_fixS)
    fgrad = loss_mode -> first(CP.grad_neg_elbo_sites(
        h0S, (;), loss_mode, ϕS, rnormPM, sample_argsS, indiv_args, nljoint_args_fixS; n_MC_val))
    primal_elbo = fprimal(NegElbo())
    grad_elbo = fgrad(NegElbo())
    #
    # no fixed components: same as NegElbo
    lm_nan = NegElboFixϕgμI(fill(NaN, n_θM, n_indiv_train))
    @test fprimal(lm_nan) ≈ primal_elbo
    @test all(map(≈, fgrad(lm_nan), grad_elbo))
    #
    # previous behavior: no gradient of locations to g, but to scaling
    grad_all = fgrad(NegElboFixϕgμI())
    @test grad_all.ϕqI ≈ grad_elbo.ϕqI
    @test !(grad_all.ϕg ≈ grad_elbo.ϕg)
    #
    # fix the second location component to site-specific values
    ζms_fix = fill(NaN, n_θM, n_indiv_train)
    ζms_fix[2,:] .= 0.3 .+ 0.01 .* (1:n_indiv_train)
    ζ2 = ζms_fix[2, indiv_args.i_indiv_train]
    λ = 5.0
    lm0 = NegElboFixϕgμI(ζms_fix; λ = 0.0)
    lmλ = NegElboFixϕgμI(ζms_fix; λ)
    w = λ * n_indiv_train / n_indiv_batch
    fpenalty = ϕg -> w / 2 * sum(abs2, CP.apply_model(g, indiv_args.xM, ϕg)[2,:] .- ζ2)
    @test fprimal(lmλ) ≈ fprimal(lm0) + fpenalty(ϕS.ϕg) rtol = 1e-5
    # replaced location changes the ELBO
    @test !(fprimal(lm0) ≈ primal_elbo)
    grad0 = fgrad(lm0)
    gradλ = fgrad(lmλ)
    # penalty only acts on g
    @test gradλ.ϕqP ≈ grad0.ϕqP
    @test gradλ.ϕqI ≈ grad0.ϕqI
    dϕg_penalty = DI.gradient(fpenalty, DI.AutoForwardDiff(), ϕS.ϕg)
    @test gradλ.ϕg - grad0.ϕg ≈ dϕg_penalty rtol = 1e-4
end

@testset "LinearPopCovarApplicator" begin
    n_covPL = length(pbm_covar_indices2)
    n_bL = n_θM * n_covPL
    n_ML = n_M + n_bL # MeanUniScaling outputs followed by coefficients B
    chainL = Lux.Chain(
        Lux.Dense(n_cov => n_cov * 4, tanh),
        Lux.Dense(n_cov * 4 => n_cov * 4, tanh),
        Lux.Dense(n_cov * 4 => n_ML, logistic, use_bias = false)
    )
    # Float64 for finite differences
    gL0, ϕgL = construct_ChainsApplicator(StableRNG(1), chainL, Float64)
    gL = LinearPopCovarApplicator(gL0, n_θM, n_covPL; b_width = 0.5)
    @test CP.n_outputs_linpopcovar(gL) == n_bL
    @test CP.n_outputs_linpopcovar(gL0) == 0
    xML = randn(StableRNG(2), n_cov, n_indiv_batch)
    ϕgLv = collect(ϕgL)
    # coefficients are mapped to (-b_width, b_width), out-of-place and in-place
    y0 = CP.apply_model(gL0, xML, ϕgLv)
    yL = CP.apply_model(gL, xML, ϕgLv)
    @test yL[1:n_M, :] == y0[1:n_M, :]
    @test yL[(n_M+1):end, :] ≈ 0.5 .* (2 .* y0[(n_M+1):end, :] .- 1)
    ϕmsL = similar(yL)
    CP.g_apply!(ϕmsL, ϕgLv, xML, ζsP, pbm_covar_indices2, gL, xMP, false)
    @test ϕmsL ≈ yL
    #
    # expansion across MC samples of residuals of population covariates
    rP = ζsP[pbm_covar_indices2, :] .- vec(sum(ζsP[pbm_covar_indices2, :]; dims = 2)) ./ n_MC
    ϕm_mc = zeros(n_ML, n_MC)
    ϕm1 = yL[:, 1]
    ϕm_pos = copy(CP.expand_ϕm_linpopcovar!(ϕm_mc, ϕm1, rP, n_θM))
    @test size(ϕm_pos) == (n_M, n_MC)
    B = reshape(ϕm1[(n_M+1):end], n_θM, n_covPL)
    @test ϕm_pos[1:n_θM, :] ≈ ϕm1[1:n_θM] .+ B * rP
    @test ϕm_pos[(n_θM+1):n_M, :] == repeat(ϕm1[(n_θM+1):n_M], 1, n_MC)
    @test CP.expand_ϕm_linpopcovar!(ϕm_mc, ϕm1, nothing, n_θM) === ϕm1
    # the mean across residuals is the point prediction at zero residuals
    @test sum(ϕm_pos; dims = 2) ./ n_MC ≈ ϕm1[1:n_M]
    #
    # hand-crafted gradient matches finite differences of the primal
    hL = prepare_elbo_helpers(approxS_spec, ϕgL, ϕqP; n_θP, n_θM, n_indiv_batch, n_MC, n_cov, 
        n_covP = n_covPL, n_M = n_ML, cor_ends, n_obs)
    ϕL = (;ϕg = ϕgLv, ϕqP = copy(ϕqP), ϕqI = CA.getdata(ϕqIcS))
    sample_argsL = (; approx = approxS, g = gL, is_testmode = false, 
        pbm_covar_indices = pbm_covar_indices2, intϕqP, intϕqI = intϕqIS, cor_ends, 
        transP, transM, n_indiv_train = n_indiv_batch)
    indiv_argsL = (;indiv_args1..., xM = xML)
    nljoint_args_fixS = (; nljoint_args_fix..., f! = pbm_col)
    CP.randnPM!(StableRNG(1234), rnormPM)
    fprimal = ϕ -> CP.neg_elbo_sites!(
        hL, NegElbo(), ϕ, rnormPM, sample_argsL, indiv_argsL, nljoint_args_fixS)
    gradL, _ = CP.grad_neg_elbo_sites(
        hL, (;), NegElbo(), ϕL, rnormPM, sample_argsL, indiv_argsL, nljoint_args_fixS; n_MC_val)
    @test fprimal(ϕL) ≈ fprimal(ϕL) # deterministic given rnormPM
    ε = 1e-6
    for k in keys(ϕL)
        d = randn(StableRNG(3), length(ϕL[k]))
        ϕ_plus = merge(ϕL, NamedTuple{(k,)}((ϕL[k] .+ ε .* d,)))
        ϕ_minus = merge(ϕL, NamedTuple{(k,)}((ϕL[k] .- ε .* d,)))
        fd = (fprimal(ϕ_plus) - fprimal(ϕ_minus)) / (2ε)
        @test dot(gradL[k], d) ≈ fd rtol = 1e-4
    end
    #
    # per-site computation with residuals of population covariates does not allocate
    fprimal(ϕL) # fill hL buffers
    hiL = hL.helpers_indiv[1]
    nljoint_args_indsL = NamedTuple{keys(indiv_argsL)[2:end]}(values(indiv_argsL)[2:end])
    nljoint_args_indL = NamedTuple{keys(nljoint_args_indsL)}(
        first(zip_eachlastdims(nljoint_args_indsL)))
    rPL = CP.view_rP_linpopcovar(hL.ζsP_resid, pbm_covar_indices2, gL)
    @test size(rPL) == (n_covPL, n_MC)
    ϕmL1 = hL.ϕms[:, 1]
    ϕqIcL = intϕqIS(ϕL.ϕqI)
    # pass arguments through function to avoid allocations by global variables
    function alloc_compute_nelboi_zL(hi, loss_mode, approx, rnormM, nljoint_args_indi, ϕm, ϕqIc, 
        θsP, cor_endsM, transM, nljoint_args_fix, n_indiv_train, n_site, rP)
        CP.compute_nelboi_z!(hi, loss_mode, approx, rnormM, nljoint_args_indi, ϕm, ϕqIc, 
            θsP, cor_endsM, transM, nljoint_args_fix, n_indiv_train, n_site, rP) # warmup
        @test (@allocated CP.compute_nelboi_z!(hi, loss_mode, approx, rnormM, nljoint_args_indi, 
            ϕm, ϕqIc, θsP, cor_endsM, transM, nljoint_args_fix, n_indiv_train, n_site, rP)) == 0
    end
    for loss_mode in (NegElbo(), NegLogDensity())
        alloc_compute_nelboi_zL(hiL, loss_mode, approxS, rnormPM.M[1], nljoint_args_indL, ϕmL1, 
            ϕqIcL, hL.θsP, cor_ends.M, transM, nljoint_args_fixS, n_indiv_batch, n_indiv_batch, rPL)
    end
end
