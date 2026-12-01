using Test
using HybridVariationalInference
using HybridVariationalInference: HybridVariationalInference as CP
#using HybridVariationalInference: HybridVariationalInference as HVI
using StableRNGs
using Random
using Statistics
using ComponentArrays: ComponentArrays as CA
using StaticArrays: StaticArrays as SA
using Bijectors

using SimpleChains
using MLUtils
import Zygote

import Optimization
using OptimizationOptimisers
using MLDataDevices

using CUDA: CUDA
using Flux
using GPUArraysCore

using Suppressor

gdev = gpu_device()
cdev = cpu_device()

prob = DoubleMM.DoubleMMCase()
scenario = Val((:default,))


#using Flux
#scenario = Val((:use_Flux,))
#scenario = Val((:use_Flux,:f_on_gpu))

n_site, n_batch = get_hybridproblem_n_indiv_train_and_batch(prob; scenario)
par_templates = get_hybridproblem_par_templates(prob; scenario)

@testset "get_hybridproblem_priors" begin
    θall = vcat(par_templates...)
    priors = get_hybridproblem_priors(prob; scenario)
    @test mode(priors[:K2]) == θall.K2
    @test quantile(priors[:K2], 0.95) ≈ θall.K2 * 3 # fitted in f_doubleMM
end

@testset "gen_hybridproblem_synthetic clustered_sites" begin
    scenario = Val((:clustered_sites,:exactML))
    scenario = Val((:clustered_sites,))
    par_templates = get_hybridproblem_par_templates(prob; scenario)
    rng = StableRNG(111) # make sure to be the same as when constructing train_dataloader
    (; xM, θP_true, θMs_true, xP,  y_true,  y_o, y_unc,
    ) = gen_hybridproblem_synthetic(rng, prob; scenario);
    @test eltype(xM) == eltype(θP_true) == eltype(θMs_true) == Float32
    n_sites_cluster, clusters = CP.get_clusters(n_site; scenario)
    θM_cl_center = map(x -> CA.getdata(par_templates.θM) .* x, [0.8, 1.0, 1.2])
    #(; transP, transM) = get_hybridproblem_transforms(prob; scenario)
    #ζM_cl_center = Ref(inverse(transM)(CA.getdata(par_templates.θM))) .* [0.8, 1.0, 1.2] # cluster centers
    # i = 1 # i = 2 # i = 3
    for i in 1:length(n_sites_cluster)
        #@show i
        local i_sites_i = findall(clusters .== i)
        @test all(isapprox.(
            vec(mean(CA.getdata(θMs_true[:,i_sites_i]); dims = 2)), θM_cl_center[i], rtol = 0.05))
        @test all(isapprox.(vec(std(CA.getdata(θMs_true[:,i_sites_i]); dims = 2)) ./ θM_cl_center[i],
            0.05, rtol = 0.5))
    end
    @test size(xP) == (16, n_site)
    @test size(y_o) == (8, n_site)
    # test same results for same rng
    rng2 = StableRNG(111)
    gen2 = gen_hybridproblem_synthetic(rng2, prob; scenario)
    @test gen2.y_o == y_o
    # @usingany UnicodePlots
    # histogram(θMs_true[1,:], nbins = 30)
    # histogram(xM[1,:], nbins = 30)
    # histogram(y_o[1,:], nbins = 30) 
    # histogram(y_o[4,:], nbins = 30)   # only vague pattern of clustering in obs
    # histogram(y_o[8,:], nbins = 30)
end

() -> begin
    # fit a neural network to predict the parameters of the clusters from the covariates
    # and test, if covariates hold enough information to predict the parameters
    g, ϕg0 = get_hybridproblem_MLapplicator(prob; scenario)
    ϕg = ϕg0
    transMs = StackedArray(get_hybridproblem_transforms(prob; scenario).transM, n_site)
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
i_sites = 1:n_site
fneglogden = get_hybridproblem_neg_logden_obs(prob; scenario)

@testset "gen_hybridproblem_synthetic" begin
    @test eltype(xM) == eltype(θP_true) == eltype(θMs_true) == Float32
    @test isapprox(
        vec(mean(CA.getdata(θMs_true); dims = 2)), CA.getdata(par_templates.θM), rtol = 0.02)
    @test isapprox(vec(std(CA.getdata(θMs_true); dims = 2)),
        CA.getdata(par_templates.θM) .* 0.1, rtol = 0.1)
    @test size(xP) == (16, n_site)
    @test size(y_o) == (8, n_site)

    # test same results for same rng
    rng2 = StableRNG(111)
    gen2 = gen_hybridproblem_synthetic(rng2, prob; scenario)
    @test gen2.y_o == y_o
end


@testset "f_doubleMM_Matrix" begin
    is = repeat((1:length(θP_true))', n_site)
    θvec = CA.ComponentVector(P = θP_true, Ms = θMs_true)
    #xPM = map(xP1s -> repeat(xP1s', n_site), xP[1])
    #xPM = (S1 = CA.getdata(xP[:S1, :])', S2 = CA.getdata(xP[:S2, :])')
    xPM = xP
    #θ = hcat(θP_true[is], θMs_true')
    intθ1 = get_concrete(ComponentArrayInterpreter(vcat(θP_true, θMs_true[:, 1])))
    #θpos = get_positions(intθ1)
    intθ = get_concrete(ComponentArrayInterpreter((n_site,), intθ1))
    # TODO replace is by ComponentArrayInterpreter
    fy = let is = is, intθ = intθ
        (θvec, xPM) -> begin
            θ = hcat(CA.getdata(θvec.P[is]), CA.getdata(θvec.Ms'))
            θc = intθ(θ)
            y = CP.DoubleMM.f_doubleMM_sites(θc, xPM)
            #y = @inferred CP.DoubleMM.f_doubleMM(θ, xPM, intθ)
            # @descend_code_warntype CP.DoubleMM.f_doubleMM(θ, xPM, intθ)
            #y = CP.DoubleMM.f_doubleMM(θ, xPM, θpos)
        end
    end
    (y, _addq) = @inferred fy(θvec, xPM)

    f_batch = PBMSiteApplicator(CP.DoubleMM.f_doubleMM; 
        θP = θP_true, θM = θMs_true[:,1], θFix=CA.ComponentVector(), xPvec=xP[:,1])
    (y_exp, _addq_exp) = f_batch(θP_true, θMs_true', xP)
    @test y == y_exp
    ygrad = Zygote.gradient(θv -> sum(fy(θv, xPM)[1]), θvec)[1]
    if gdev isa MLDataDevices.AbstractGPUDevice
        # θg = gdev(θ)
        # xPMg = gdev(xPM)
        # yg = CP.DoubleMM.f_doubleMM(θg, xPMg, intθ);
        θvecg = gdev(θvec); # errors without ";"
        xPMg = CP.apply_preserve_axes(gdev, xPM); 
        #yg, _addg = fy(θvecg, xPMg)
        yg, -addg = @inferred fy(θvecg, xPMg);
        #@usingany Cthulhu
        #@descend_code_warntype fy(θvecg, xPMg)
        @test cdev(yg) == y_exp
        ygradg = Zygote.gradient(θv -> sum(fy(θv, xPMg)[1]), θvecg)[1];
        @test ygradg isa CA.ComponentArray
        @test CA.getdata(ygradg) isa GPUArraysCore.AbstractGPUArray
        ygradgc = CP.apply_preserve_axes(cdev, ygradg) # can print the cpu version
        # ygradgc.P .- ygrad.P
        # ygradgc.Ms
    end
end

@testset "neg_logden_obs Matrix" begin
    is = repeat(axes(θP_true, 1)', n_site)
    θvec = CA.ComponentVector(P = θP_true, Ms = θMs_true)
    xPM = xP #(S1 = CA.getdata(xP[:S1, :])', S2 = CA.getdata(xP[:S2, :])')
    #θ = hcat(θP_true[is], θMs_true')
    intθ1 = get_concrete(ComponentArrayInterpreter(vcat(θP_true, θMs_true[:, 1])))
    #θpos = get_positions(intθ1)
    intθ = get_concrete(ComponentArrayInterpreter((n_site,), intθ1))
    fcost = let is = is, intθ = intθ, fneglogden=fneglogden
        (θvec, xPM, y_o, y_unc) -> begin
            θ = hcat(CA.getdata(θvec.P[is]), CA.getdata(θvec.Ms'))
            θc = intθ(θ)
            y = CP.DoubleMM.f_doubleMM_sites(θc, xPM)[1]
            #y = CP.DoubleMM.f_doubleMM(θ, xPM, θpos)
            res = sum(fneglogden(y_o, y, y_unc)) # sum across sites
            res
        end
    end
    #fcost = CP.tmp_fcost(is, intθ, fneglogden)
    cost = @inferred fcost(θvec, xPM, y_o, y_unc)
    # @descend_code_warntype fcost(θvec, xPM, y_o, y_unc)
    ygrad = Zygote.gradient(θv -> fcost(θv, xPM, y_o, y_unc), θvec)[1]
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

@testset "loss_g" begin
    g, ϕg0 = get_hybridproblem_MLapplicator(rng, prob; scenario)
    (; transP, transM) = get_hybridproblem_transforms(prob; scenario)
    n_site, n_batch = get_hybridproblem_n_indiv_train_and_batch(prob; scenario)
    transMs = StackedArray(transM, n_batch)
    xM_batch = xM[:, 1:n_batch]
    θMs_true_tb = θMs_true[:, 1:20]'

    loss_g = let θMs_true_tb = θMs_true_tb
        function loss_g_inner(ϕg, x, g, transMs)
            # @show first(x,5)
            # @show first(ϕg,5)
            ζMs = g(x, ϕg)' # predict the parameters on unconstrained space
            # need to transpose, so that each parameter is a column -> for  extend_stacked_nrow
            θMs = transMs(ζMs)
            # @show first(ζMs,5)
            #θMs = reduce(hcat, map(transM, eachcol(ζMs_parfirst))) # transform each column
            loss = sum(abs2, θMs .- θMs_true_tb)
            return loss, θMs
        end
    end
    l = @inferred loss_g(ϕg0, xM_batch, g, transMs)
    @test isfinite(l[1])
    Zygote.gradient(ϕg -> loss_g(ϕg, xM_batch, g, transMs)[1], ϕg0)
    #
    # actual optimization (do not need to test each time)
    () -> begin
        #histogram(ϕg0)
        optf = Optimization.OptimizationFunction(
            (ϕg, p) -> loss_g(ϕg, xM_batch, g, transMs)[1],
            Optimization.AutoZygote())
        optprob = Optimization.OptimizationProblem(optf, ϕg0)
        #res = Optimization.solve(optprob, Adam(0.02), callback = callback_loss(100), maxiters = 600);
        res = Optimization.solve(optprob, Adam(0.02), maxiters = 600)
        #
        ϕg_opt1 = res.u
        #histogram(ϕg_opt1) # all similar magnitude around zero
        #first(ϕg_opt1,5)
        pred = loss_g(ϕg_opt1, xM_batch, g, transMs)
        θMs_tr_pred = θMs_pred_1 = pred[2]
        #scatterplot(vec(θMs_true_tb), vec(θMs_tr_pred))
        #@test cor(vec(θMs_true), vec(θMs_tr_pred)) > 0.9
        @test cor(θMs_true_tb[:, 1], θMs_tr_pred[:, 1]) > 0.9
        @test cor(θMs_true_tb[:, 2], θMs_tr_pred[:, 2]) > 0.9
    end
end

#redirect_stderr(open(touch(tempname()), "r"))

@testset "loss_gf" begin
    #----------- fit g and θP to y_o  (without uncertainty, without transforming θP)
    g, ϕg0 = get_hybridproblem_MLapplicator(prob; scenario)
    pt = get_hybridproblem_par_templates(prob; scenario)
    (; transP, transM) = get_hybridproblem_transforms(prob; scenario)
    n_site, n_site_batch = get_hybridproblem_n_indiv_train_and_batch(prob; scenario)
    frac_cluster_all = fill(1, n_site)
    pbm_spec = get_hybridproblem_PBModelSpec(prob; scenario)
    f = get_PBModelApplicator
    py = get_hybridproblem_neg_logden_obs(prob; scenario)
    priors = get_hybridproblem_priors(prob; scenario)
    priorsP = Tuple(priors[k] for k in keys(par_templates.θP))
    priorsM = Tuple(priors[k] for k in keys(par_templates.θM))

    par_ranef = (:r1, :K1)
    ranef_spec = get_hybridproblem_ranef(prob; scenario)
    #ranef_spec = RandomEffects(par_ranef)
    #ranef_spec = NullRandomEffects()
    ranef = get_ranef_computer(ranef_spec, keys(pt.θM), n_site, one(eltype(pt.θM)))
    ϕq_ranef = setup_ϕq_ranef(ranef)
    intϕ = ComponentArrayInterpreter(CA.ComponentVector(
        ϕg = 1:length(ϕg0), 
        ϕq = CA.ComponentVector(
            μP=par_templates.θP,
            ranef=ϕq_ranef
            )
        ))
    p = p0 = vcat(ϕg0,
        CP.apply_preserve_axes(inverse(transP), par_templates.θP) .-
        convert(eltype(ϕg0), 0.1),  # slightly disturb θP_true
        ϕq_ranef,
    )
    #p = p0 = vcat(ϕg_opt1, par_templates.θP);  # almost true

    # Pass the site-data for the batches as separate vectors wrapped in a tuple
    # train_loader = MLUtils.DataLoader(
    #     (xM, xP, y_o, y_unc, i_sites), batchsize = n_site_batch)
    train_loader = get_hybridproblem_train_dataloader(prob; scenario)
    i_indiv_train = train_loader.data[5]
    n_indiv_train = length(i_indiv_train)
    i_indiv_train_all = setdiff(1:size(xM,2),CP.get_i_sites_test(prob; scenario))
    @assert train_loader.data[1:4] == (xM[:,i_indiv_train_all], xP[:,i_indiv_train_all], y_o[:,i_indiv_train_all], y_unc[:,i_indiv_train_all])
    pbm_covars = get_hybridproblem_pbmpar_covars(prob; scenario)
    #intθP = ComponentArrayInterpreter(pt.θP)
    #intθMs_batch = ComponentArrayInterpreter((n_batch,), pt.θM)
    #intθMs_site = ComponentArrayInterpreter((n_site,), pt.θM)

    #loss_gf = get_loss_gf(g, transM, f,  intϕ; gdev = identity)
    loss_gf = get_loss_gf(g, transM, transP, f,  py, intϕ;
        pbm_covars, n_site_batch = n_batch, priorsP, priorsM, par_templates,
        ranef, frac_cluster_all,
        is_omit_priors = Val(true),
        )
    f2 = create_nsite_applicator(f, n_indiv_train)
    loss_gf_site = get_loss_gf(g, transM, transP, f2, py, intϕ;
        pbm_covars, n_site_batch = n_indiv_train, priorsP, priorsM, par_templates,
        ranef, frac_cluster_all, is_omit_priors = Val(true))
    nLcomponents = @inferred loss_gf(p0, first(train_loader)...; is_testmode=true)
    () -> begin
        ref_loss_gf = get_loss_gf(g, transM, transP, f,  py, intϕ;
            pbm_covars, n_site_batch = n_batch, priorsP, priorsM, par_templates,
            ranef, frac_cluster_all,
            is_omit_priors = Val(true),
            )
        ref_nLcomponents = ref_loss_gf(p0, first(train_loader)...; is_testmode=true)
        
    end
    nLjoint = @inferred first(nLcomponents)
    # p01 = copy(p0); p01[end] = 5.0 
    p01 = copy(p0); 
    if ranef_spec isa RandomEffects 
        p01[intϕ(1:length(p01)).ϕq.ranef.β[1:5]] .= 2.0 # one of the beta
    end
    nLjoint2 = @inferred first(loss_gf(p01, first(train_loader)...; is_testmode=true))
    @test nLjoint2 >= nLjoint
    nLcomponents3 = loss_gf(p01, first(train_loader)...; is_testmode=true, ignore_ranef=Val(true))
    nLjoint3 = @inferred first(nLcomponents3)
    @test nLjoint3 ≈ nLjoint - nLcomponents.nLRanef
    (xM_batch, xP_batch, y_o_batch, y_unc_batch, i_sites_batch) = first(train_loader)
    # @usingany Cthulhu
    # @descend_code_warntype loss_gf(p0, xM_batch, xP_batch, y_o_batch, y_unc_batch, i_sites_batch)
    tmp = Zygote.gradient(
        p0 -> first(loss_gf(
            p0, xM_batch, xP_batch, y_o_batch, y_unc_batch, i_sites_batch; is_testmode=false)), CA.getdata(p0))
    #intϕ(tmp[1]).ϕq.ranef.β[i_sites_batch,:]
    tmp = Zygote.gradient(
        p0 -> first(loss_gf(
            p0, xM_batch, xP_batch, y_o_batch, y_unc_batch, i_sites_batch; is_testmode=false)), CA.getdata(p01))
    # test that gradient of all random effects is zero with argument ignore_ranef=Val(true)
    tmp3 = Zygote.gradient(
        p0 -> first(loss_gf(
            p0, xM_batch, xP_batch, y_o_batch, y_unc_batch, i_sites_batch; 
            is_testmode=false,ignore_ranef=Val(true))), CA.getdata(p0))
    @test all(intϕ(tmp3[1]).ϕq.ranef .== zero(eltype(p0)))
    intϕ(first(tmp)).ϕq
    p0_norand = if !(ranef_spec isa NullRandomEffects)
        # first optimized without random effects, to start from good parameter set
        optf0 = Optimization.OptimizationFunction((ϕ, data) -> first(loss_gf(
            ϕ, data...; is_testmode=false, ignore_ranef = Val(true))),
            Optimization.AutoZygote())
            #Optimization.AutoFiniteDiff())
        optprob0 = Optimization.OptimizationProblem(optf0, CA.getdata(p0), train_loader)
        res0 = Optimization.solve(
            #optprob, Adam(0.02), callback = callback_loss(100), maxiters = 5000);
            optprob0, Adam(0.02),
            epochs = 30,
            )
        intϕ(res0.u).ϕq.ranef
        intϕ(p00).ϕq.ranef
        res0.u
    else
        p0    
    end

    optf = Optimization.OptimizationFunction((ϕ, data) -> first(loss_gf(ϕ, data...; is_testmode=false)),
        Optimization.AutoZygote())
        #Optimization.AutoFiniteDiff())
    optprob = Optimization.OptimizationProblem(optf, CA.getdata(p0_norand), train_loader)

    res = #@suppress begin
        Optimization.solve(optprob, Adam(0.02),
        #Optim.Options(checkfinite = false),
        #callback = callback_loss(100), 
        epochs = 40,
        #epochs = 90,
        )
    #end
    (;nLjoint_pen, y_pred, θMs_tr_pred, θP_pred, nLy, nLprior_P, nLprior_M, loss_penalty) = loss_gf_site(
        res.u, train_loader.data...; is_testmode=true)
    #(nLjoint,  y_pred, θMs_tr_pred, θP, nLy, nLprior_P, nLprior_M, loss_penalty) = loss_gf(p0, xM, xP, y_o, y_unc);
    ϕq_opt = intϕ(res.u).ϕq
    ϕq_opt.ranef
    intϕ(p0).ϕq.ranef
    #ϕq_opt.ranef.β[i_indiv_train,:]

    θMs_tr_pred = CA.ComponentArray(θMs_tr_pred, CA.getaxes(θMs_true'))
    #TODO @test isapprox(par_templates.θP, intϕ(res.u).μP, rtol = 0.15)
    #@test cor(vec(θMs_true), vec(θMs_tr_pred)) > 0.8
    @test cor(θMs_true'[i_indiv_train_all, 1], θMs_tr_pred[:, 1]) > 0.8
    @test cor(θMs_true'[i_indiv_train_all, 2], θMs_tr_pred[:, 2]) > 0.8
    # started from low values -> increased but not too much above true values
    # logpdf.(priorsP, θP_pred)
    # logpdf.(priorsP, par_templates.θP)
    @test all(transP(intϕ(p0).ϕq.μP) .< θP_pred .< (1.2 .* θP_true))
    @test all(0.8 .* θP_true .< θP_pred .< (1.2 .* θP_true))

    () -> begin
        #@usingany UnicodePlots
        pdf(priorsP[1], θP_pred[1])
        pdf(priorsP[1], θP_true[1])
        pdf(priorsP[1], transP(intϕ(p0).μP)[1])
        #pdf(priorsM[1], transP(intϕ(p0).μP)[1])

        quantile.(priorsM[2], [0.05, 0.5, 0.95])
        train_data = NamedTuple{(:xM, :xP, :y, :y_unc, :i_site)}(train_loader.data)        
        l0 = loss_gf_site(p0, train_data...; is_testmode=true)
        lopt = loss_gf_site(res.u, train_data...; is_testmode=true)
        _yt = f2(θP_true, θMs_true[:,i_indiv_train_all]', train_data.xP)[1]
        _yt == y_true[:,i_indiv_train_all]
        yp = f2(lopt.θP_pred, lopt.θMs_tr_pred, train_data.xP)[1]
        yp == lopt.y_pred
        scatterplot(vec(y_true[:,i_indiv_train_all]), vec(train_data.y))
        scatterplot(vec(lopt.y_pred), vec(train_data.y))
        sum(py(train_data.y, lopt.y_pred, train_data.y_unc))
        sum(py(train_data.y, y_true[:,i_indiv_train_all], train_data.y_unc))
        # better loglik with true ϕP2? no, wrong θMs cause wrong better θP
        θP_test = [lopt.θP_pred[1], θP_true[2]] 
        ymod = f2(θP_test, lopt.θMs_tr_pred, train_data.xP)[1]
        sum(py(train_data.y, ymod, train_data.y_unc))
        #
        scatterplot(θMs_true'[i_indiv_train_all,1], θMs_tr_pred[:,1])
        scatterplot(θMs_true'[i_indiv_train_all,2], θMs_tr_pred[:,2])
        scatterplot(vec(y_o[:,i_indiv_train_all]), vec(y_pred))
        hcat(par_templates.θP, intϕ(p0).μP, intϕ(res.u).μP, transP(intϕ(p0).μP), θP_pred)
    end
end

if gdev isa MLDataDevices.AbstractGPUDevice
    scenario = Val((:use_Flux,:use_gpu))
    g, ϕg0 = get_hybridproblem_MLapplicator(rng, prob; scenario)
    ϕg0_gpu = gdev(ϕg0)
    xM_gpu = gdev(xM)
    g_gpu = gdev(g)

    @testset "transfer NormalScalingModelApplicator to gpu" begin
        @test g_gpu.μ isa GPUArraysCore.AbstractGPUArray
        y_gpu = g_gpu(xM_gpu, ϕg0_gpu)
        @test y_gpu isa GPUArraysCore.AbstractGPUArray
        y = g(xM, ϕg0)
        @test cdev(y_gpu) ≈ y
    end
end
