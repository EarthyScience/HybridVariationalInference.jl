using Test
using HybridVariationalInference
using HybridVariationalInference: HybridVariationalInference as CP
using HybridVariationalInference: HybridVariationalInference as HVI
using SimpleChains
using StableRNGs

#import Zygote
import Enzyme
import DifferentiationInterface as DI
backend = DI.AutoEnzyme()


#import CUDA, cuDNN
using MLDataDevices

gdev = gpu_device()
cdev = cpu_device()

using OptimizationOptimisers
import CommonSolve: solve
using Lux  # in order to load extension

# TODO actually construct NANs in driver
scenario_base = Val((:use_Lux,:usePopPBM,:use_rangescaling,:omit_r0,:covarK2,:uniscaling,))  
scenario = scenario_base
call_only = true

function test_scen(scenario, call_only = true) 
    scen = CP._val_value(scenario)
    @show scen
    # call_only = false   # for longer runs to inspect convergence
    #scen = CP._val_value(scenario)
    prob = HybridProblem(DoubleMM.DoubleMMCase(); scenario);
    pt = get_hybridproblem_par_templates(prob)
    n_θM = length(pt.θM)
    # population covariates require a LinearPopCovarApplicator
    if !isempty(get_hybridproblem_pbmpar_covars(prob; scenario))
        @test prob.g isa LinearPopCovarApplicator
    end
    if (:use_rangescaling ∈ scen)
        g_scaled = prob.g isa LinearPopCovarApplicator ? prob.g.app : prob.g
        @test g_scaled isa RangeScalingModelApplicator
    end
    solver_point = HybridSolverSite(; alg = OptimizationOptimisers.Adam(0.001))
    rng = StableRNG(111)
    res_point = solve(rng, prob, solver_point, NegLogDensity(); scenario, 
        epochs = call_only ? 1 : 600, 
        patience = call_only ? 1 : 20);
    solver_elbo1 =  HybridSolverSite(; alg = OptimizationOptimisers.Adam(0.001))
    # fix the location outputs of g to its predictions after the point fit at each training site
    #    to avoid overfitting, keep fixed parameters some epoch before best (ϕc_old)
    ζms_fix = HVI.predict_point_ML(prob, res_point.ϕc_old; scenario)[1:length(pt.θM), :]
    @view(ζms_fix[(n_θM + 1):end,:]) .= eltype(ζms_fix)(NaN)
    n_batch = get_hybridproblem_n_batchmax(prob; scenario)
    res_elbo1 = solve(rng, prob, solver_elbo1, NegElboFixϕgμI(ζms_fix; λ = n_batch); 
        ϕ0c = res_point.ϕc_old, 
        epochs = call_only ? 1 : 1_000, 
        patience = call_only ? 1 : 200,);
    # the penalty keeps g's predictions of the fixed locations close to ζms_fix
    ζms_elbo1 = HVI.predict_point_ML(prob, res_elbo1.ϕc; scenario)
    @test isapprox(ζms_elbo1[1:length(pt.θM), :], ζms_fix; rtol = 0.05)
    #scatterplot(ζms_elbo1[1,:], ζms_elbo1[end,:])
    solver_elbo =  HybridSolverSite(; alg = OptimizationOptimisers.Adam(0.0001),
        n_MC_val = call_only ? Val(3) : Val(16), 
        n_MC_test_val = call_only ? Val(8) : Val(128) 
        )
    res_elbo = solve(rng, prob, solver_elbo, NegElbo(); 
        ϕ0c = res_elbo1.ϕc, 
        epochs = call_only ? 1 : 1_000, 
        patience = call_only ? 1 : 200,);
    #scatterplot(first.(res_elbo.loss_test_hist), last.(res_elbo.loss_test_hist))
    ζms_elbo = HVI.predict_point_ML(prob, res_elbo.ϕc; scenario)
    #scatterplot(ζms_elbo[1,:], ζms_elbo[end,:])
    @test all(map(x -> all(isfinite, x), res_elbo.ϕc))
    #
    keys_predict_indiv = (:ζsM, :nLy)
    pred_point_pop, pred_point_ind = HVI.predict_point(prob, res_elbo.ϕc; keys_predict_indiv)
    @test size(pred_point_ind.ζsM,2) == get_hybridproblem_n_indiv_train(prob; scenario)
    # pred_point_ind.nLy # may use to inspect largest deviations
    #
    # predicting y fails in the presence of NaN
    pred_pop, pred_ind = HVI.predict_stat(rng, prob, res_elbo.ϕc; keys_predict_indiv)
    @test size(pred_ind[1],3) == get_hybridproblem_n_indiv_train(prob; scenario) 
    size(pred_ind.nLy) # n_obs x n_stat x n_indiv
    #pred_ind.nLy[:,"std",:] ./ pred_ind.nLy[:,"mean",:]
end

@testset "HybridPointSolver base" begin
    scenario = scenario_base
    test_scen(scenario)
end

@testset "HybridPointSolver partialbatch" begin
    # using a batchsize of 17 to force a smaller batch in the end
    scenario = Val((HVI._val_value(scenario_base)..., :partialbatch,))
    #test_scen(scenario) # TOOD uncomment when working
end

@testset "HybridPointSolver useSitePBM" begin
    scenario = Val((setdiff(HVI._val_value(scenario_base), (:usePopPBM,))..., :useSitePBM))
    test_scen(scenario)
end

@testset "HybridPointSolver normalscaling" begin
    scenario = Val((setdiff(HVI._val_value(scenario_base), (:use_rangescaling,))...,))
    test_scen(scenario)
end

@testset "HybridPointSolver include r0" begin
    scenario = Val((setdiff(HVI._val_value(scenario_base), (:omit_r0,))...,))
    test_scen(scenario)
end

@testset "HybridPointSolver MeanHVIApprox" begin
    scenario = Val((setdiff(HVI._val_value(scenario_base), (:uniscaling,))...,))
    test_scen(scenario)
end

@testset "HybridPointSolver driverNaN" begin
    scenario = Val((HVI._val_value(scenario_base)..., :driverNAN,))
    #scenario = Val((setdiff(HVI._val_value(scenario_base), (:uniscaling,))..., :driverNAN,))
    test_scen(scenario)
end

@testset "HybridPointSolver noglobals and no covarK2" begin
    # with no population parameters, cannot have covariates with population parameters
    scenario = Val((setdiff(HVI._val_value(scenario_base), (:covarK2,))..., :no_globals))
    test_scen(scenario)
end

# TODO test ranef and clustered sites
# @testset "HybridPointSolver ranef" begin
#     scenario = Val((HVI._val_value(scenario_base)..., :ranef,))
#     test_scen(scenario)
# end

# @testset "HybridPointSolver ranef clustered sites" begin
#     test_with_flux(Val((:ranef, :covarK2, :clustered_sites)))
#     test_scen(scenario)
# end



# @testset "HybridPointSolver driverNaN also PBM on gpu" begin
#     scenario = Val((:driverNAN, :use_rangescaling, :use_Lux, :use_dropout, :use_gpu, :f_on_gpu))
#     test_scen(scenario)
# end

