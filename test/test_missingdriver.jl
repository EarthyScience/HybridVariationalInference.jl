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
scenario_base = Val((:use_Lux,:usePopPBM,:use_rangescaling,:omit_r0,))  
scenario = scenario_base
scen = CP._val_value(scenario)

function test_driverNaN(scenario::Val{scen})  where scen
    #scen = CP._val_value(scenario)
    prob = HybridProblem(DoubleMM.DoubleMMCase(); scenario);
    pt = get_hybridproblem_par_templates(prob)
    if (:use_rangescaling ∈ scen)
        @test prob.g isa RangeScalingModelApplicator
    end
    solver_point = HybridSolverSite(; alg = OptimizationOptimisers.Adam(0.001))
    rng = StableRNG(111)
    res_point = solve(rng, prob, solver_point, NegLogDensity(); scenario, 
        epochs = 600, patience=20);
    solver_elbo1 =  HybridSolverSite(; alg = OptimizationOptimisers.Adam(0.001))
    res_elbo1 = solve(rng, prob, solver_elbo1, NegElboFixϕgμI(); 
        ϕ0c = res_point.ϕc_old, 
        epochs = 1_000, 
        patience = 200,);
    solver_elbo =  HybridSolverSite(; alg = OptimizationOptimisers.Adam(0.001),
        n_MC_val = Val(12), n_MC_test_val = Val(60) )
    res_elbo = solve(rng, prob, solver_elbo, NegElbo(); 
        ϕ0c = res_elbo1.ϕc, 
        epochs = 1_000, 
        patience = 20,);
    @test all(map(x -> all(isfinite, x), res_elbo.ϕc))
end

@testset "HybridPointSolver driverNaN cpu" begin
    # TODO actually construct NANs in driver
    #scenario = Val((HVI._val_value(scenario_base)..., :driverNAN,))
    test_driverNaN(scenario)
end

@testset "HybridPointSolver noglobals" begin
    scenario = Val((HVI._val_value(scenario_base)..., :no_globals))
    test_driverNaN(scenario)
end


# @testset "HybridPointSolver driverNaN also PBM on gpu" begin
#     scenario = Val((:driverNAN, :use_rangescaling, :use_Lux, :use_dropout, :use_gpu, :f_on_gpu))
#     test_driverNaN(scenario)
# end

