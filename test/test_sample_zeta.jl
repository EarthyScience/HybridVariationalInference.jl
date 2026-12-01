#using LinearAlgebra, BlockDiagonals

using Test
#using Zygote
import DifferentiationInterface as DI
import Enzyme
backend = DI.AutoEnzyme()
using HybridVariationalInference
using HybridVariationalInference: HybridVariationalInference as CP
using StableRNGs
#import CUDA, cuDNN
#using GPUArraysCore: GPUArraysCore
using MLDataDevices, Suppressor
using Random
#using SimpleChains
using ComponentArrays: ComponentArrays as CA
using Bijectors
using StableRNGs

#CUDA.device!(4)
rng = StableRNG(111)
ggdev = Suppressor.@suppress gpu_device()
cdev = cpu_device()

prob = DoubleMM.DoubleMMCase()

# scenario = Val((:no_globals,))
# scenario = Val((:default,))
scenario = Val((:use_Lux,:usePopPBM,:use_rangescaling,:omit_r0,))  # without omit_r0 ambiguous K2 estimated to high

function test_with_scenario(scenario)
    n_θP, n_θM  = length.(values(get_hybridproblem_par_templates(prob; scenario)))

    (; xM, θP_true, θMs_true, xP,  y_true,  y_o
    ) = gen_hybridproblem_synthetic(rng, prob; scenario)
    n_site, n_batch = get_hybridproblem_n_indiv_train_and_batch(prob; scenario)

    FT = Float32 #get_hybridproblem_float_type(prob; scenario)

    # set to 0.02 rather than zero for debugging non-zero correlations
    #cor_ends = (P=1:n_θP, M=[n_θM])   # need to tell that its zero parameters instead of 1
    cor_ends = (P=(n_θP == 0 ? [0] : 1:n_θP), M=[n_θM])
    ρsP = zeros(FT, get_cor_count(cor_ends.P)) .+ FT(0.02)
    ρsM = zeros(FT, get_cor_count(cor_ends.M)) .+ FT(0.02)
    (; transP, transM) = get_hybridproblem_transforms(prob; scenario)

    ϕqPc1 = CA.ComponentVector(
        μζP = [-1, 0, 1.0], 
        logσ_ζP = ones(n_MC) .* log(0.01),
        ρsP = [0.1],
        )
    ϕqIc1 = CA.ComponentVector(
        #logσ_ζM = ones(n_MC) .* log(0.02),
        logσ_ζM = log.([0.02, 0.06, 0.04]),
        ρsM = [0.1, 0.2, 0.3],
        )
    ϕqP = ϕqP2 = CA.getdata(ϕqPc1)
    ϕqI = CA.getdata(ϕqIc1)
    intϕqP = get_concrete(ComponentArrayInterpreter(ϕqPc1))
    intϕqI = get_concrete(ComponentArrayInterpreter(ϕqIc1))


    ϕq = CA.ComponentVector(;
        logσ2_ζP=fill(FT(-10.0), n_θP),
        coef_logσ2_ζMs=reduce(hcat, (FT[-10.0, 0.0] for _ in 1:n_θM)),
        ρsP,
        ρsM,
        )

    ϕq_true = CP.update_μP_by_θP(ϕq, θP_true, transP)
    ϕq = CA.ComponentVector(ϕq_true; μP = ϕq_true.μP .+ FT(0.01))

    θ_true = θ = CA.ComponentVector(;
        P=θP_true,
        Ms=θMs_true)
    ϕ_true = CA.ComponentVector(Ms = θMs_true, ϕq=ϕq_true)
    ϕ_cpu = CA.ComponentVector(Ms = θMs_true .+ FT(0.01), ϕq=ϕq)
    # initial estimate of error in θMs of 2% of true value
    ϕ_cpu_sepvar = CA.ComponentVector(Ms = θMs_true,
        ϕq = CA.ComponentVector(ϕ_cpu.ϕq; 
            logσ2_ζMs = 2 .* log.(0.02 * θMs_true .+ FT(0.01))))

    interpreters = (; pmu=ComponentArrayInterpreter(ϕ_true),
        ϕq=ComponentArrayInterpreter(ϕq)
    ) #, M=int_θM, PMs=int_θPMs)

    n_MC = 3

    # approx = MeanHVIApproximation()
    # approx = MeanHVIApproximationMat()
    # approx = CP.MeanHVIApproximationDev()
    # approx = MeanVarSepHVIApproximation()
    function test_sample_ζresid_norm(approx)    
        ϕc = approx isa MeanVarSepHVIApproximation ? copy(ϕ_cpu_sepvar) : copy(ϕ_cpu)
        ϕc.ϕq.coef_logσ2_ζMs[1,:] .= (log ∘ abs2).((0.1, 100.0))
        ϕc.ϕq.ρsM .= 0.0
        int_ϕq = get_concrete(ComponentArrayInterpreter(ϕc.ϕq))
        n_MC_pred = 300 # larger n_MC to test σ2
        n_site_batch = size(ϕc.Ms,2)
        itrain_sites = 1:n_site_batch
        #rng = StableRNG(111)
        # @inferred gives any, while Cthulhu inferres concrete type
        # ζP_resids, ζMs_parfirst_resids, σ = @inferred CP.sample_ζresid_norm(approx, rng, ϕc.Ms, ϕc.ϕq;
        #     n_MC=n_MC_pred, cor_ends, int_ϕq) 
        # @inferred first(CP.sample_ζresid_norm(approx, rng, ϕc.Ms, ϕc.ϕq;
        #     n_MC=n_MC_pred, cor_ends, int_ϕq))
        # ζP_resids, ζMs_parfirst_resids, σ = CP.sample_ζresid_norm(approx, rng, ϕc.P, ϕc.Ms, ϕc.ϕq;
        #     n_MC=n_MC_pred, cor_ends, int_ϕq) 
        itrain_sites = 1:n_site_batch
        ζP_resids, ζMs_parfirst_resids, σ = @inferred CP.sample_ζresid_norm(
            approx, rng, itrain_sites, ϕc.Ms, ϕc.ϕq;
            n_MC=n_MC_pred, cor_ends, int_ϕq) 
        #@code_warntype CP.sample_ζresid_norm(approx, rng, ϕc.Ms, ϕc.ϕq; n_MC=n_MC_pred, cor_ends, int_ϕq) 
        #@usingany Cthulhu
        #@descend_code_warntype CP.sample_ζresid_norm(approx, rng, ϕc.Ms, ϕc.ϕq; n_MC=n_MC_pred, cor_ends, int_ϕq) 
        #@test size(ζ_resid) == (length(ϕc.P) + n_site * n_θM, n_MC)
        n_θM = size(ϕc.Ms,1)
        @test size(ζP_resids) == (n_θP, n_MC_pred)
        @test size(ζMs_parfirst_resids) == (n_θM, n_site_batch, n_MC_pred)
        gr = 
            Zygote.gradient(ϕc -> begin
            ζP_resids, ζMs_parfirst_resids, σ = CP.sample_ζresid_norm(
                approx, rng, itrain_sites, ϕc.Ms, ϕc.ϕq;
                n_MC, cor_ends, int_ϕq)
            sum(ζP_resids) + sum(ζMs_parfirst_resids)
        end, ϕc)[1]
        @test length(gr) == length(ϕc)
        #
        n_θM, n_site_batch = size(ϕc.Ms)
        # intm_PMs = ComponentArrayInterpreter(
        #     P = (n_MC_pred, n_θP), Ms = (n_MC_pred, n_site_batch, n_θM))    
        # xc = intm_PMs(ζ_resid)
        # isapprox(std(xc.Ms[:,1,1]), 0.1, rtol = 0.1) # site 1 parameter 1 
        # isapprox(std(xc.Ms[:,:,1]), 0.1, rtol = 0.1) # parameter 1
        # isapprox(std(xc.Ms[:,:,2]), 100.1, rtol = 0.1) # parameter 2
        if approx isa MeanVarSepHVIApproximation
            isapprox(std(ζMs_parfirst_resids[1,1,:]), exp(ϕc.ϕq.logσ2_ζMs[1,1]/2), rtol = 0.1) # site 1 parameter 1 
            isapprox(std(ζMs_parfirst_resids[1,end,:]), exp(ϕc.ϕq.logσ2_ζMs[1,end]/2), rtol = 0.1) # site 1 parameter 1 
            isapprox(std(ζMs_parfirst_resids[end,1,:]), exp(ϕc.ϕq.logσ2_ζMs[end,1]/2), rtol = 0.1) # site 1 parameter 1 
            isapprox(std(ζMs_parfirst_resids[end,end,:]), exp(ϕc.ϕq.logσ2_ζMs[end,end]/2), rtol = 0.1) # site 1 parameter 1 
        else
            isapprox(std(ζMs_parfirst_resids[1,1,:]), 0.1, rtol = 0.1) # site 1 parameter 1 
            isapprox(std(ζMs_parfirst_resids[1,:,:]), 0.1, rtol = 0.1) # parameter 1
            isapprox(std(ζMs_parfirst_resids[2,:,:]), 100.1, rtol = 0.1) # parameter 2
        end
        #
        if ggdev isa MLDataDevices.AbstractGPUDevice
            @testset "sample_ζresid_norm gpu" begin
                ϕcd = CP.apply_preserve_axes(ggdev, ϕc); # semicolon necessary
                @test CA.getdata(ϕcd) isa GPUArraysCore.AbstractGPUArray
                #ζP, ζMs, ϕq = ϕc.P, ϕc.Ms, ϕc.ϕq
                #urandn = CUDA.randn(length(ϕc.P) + length(ϕc.Ms), n_MC) |> gpu
                #include(joinpath(@__DIR__, "uncNN", "elbo.jl")) # callback_loss
                #ζ_resid, σ = sample_ζresid_norm(urandn, ϕc.Ms, ϕc.ϕq; n_MC)
                #Zygote.gradient(ϕc -> sum(sample_ζresid_norm(urandn, ϕc.Ms, ϕc.ϕq; n_MC)[1]), ϕc)[1]; 
                # @inferred first(CP.sample_ζresid_norm(
                #     approx, rng, CA.getdata(ϕcd.Ms), CA.getdata(ϕcd.ϕq);
                #     n_MC = n_MC_pred, cor_ends, int_ϕq))
                # ζP_resids, ζMs_parfirst_resids, σ = CP.sample_ζresid_norm(
                #     approx, rng, CA.getdata(ϕcd.Ms), CA.getdata(ϕcd.ϕq);
                #     n_MC = n_MC_pred, cor_ends, int_ϕq)
                itrain_sites = 1:n_site_batch
                ζP_resids, ζMs_parfirst_resids, σ = @inferred CP.sample_ζresid_norm(
                    approx, rng, itrain_sites, CA.getdata(ϕcd.Ms), CA.getdata(ϕcd.ϕq);
                    n_MC = n_MC_pred, cor_ends, int_ϕq)
                #@descend_code_warntype CP.sample_ζresid_norm(rng, CA.getdata(ϕcd.Ms), CA.getdata(ϕcd.ϕq); n_MC = n_MC_pred, cor_ends, int_ϕq)
                @test ζP_resids isa GPUArraysCore.AbstractGPUArray
                @test ζMs_parfirst_resids isa GPUArraysCore.AbstractGPUArray
                @test size(ζP_resids) == (n_θP, n_MC_pred)
                @test size(ζMs_parfirst_resids) == (n_θM, n_site_batch, n_MC_pred)
                        # Zygote gradient for many sites, use fewer sites here
                n_site_few = 20
               # replacing Ms in ComponentVector by different length does not work on GPU
               # using workaround by NamedTuples, results in ScalarIndexing, need explicit
               # ϕcd_few = CA.ComponentVector(ϕcd; Ms = ϕcd.Ms[:,1:n_site_few]);
                ϕcd_few = CA.ComponentVector(Ms = ϕcd.Ms[:,1:n_site_few], ϕq = ϕcd.ϕq);
                #@usingany BenchmarkTools
                gr = 
                    #@profview Zygote.gradient(ϕc -> begin # type stable, most time spent in mapreduce
                    #@benchmark Zygote.gradient(ϕc -> begin # many small allocs
                    Zygote.gradient(ϕc -> begin
                    ζP_resids, ζMs_parfirst_resids, σ = CP.sample_ζresid_norm(
                        approx, rng, CA.getdata(ϕc.Ms), CA.getdata(ϕc.ϕq);
                        n_MC, cor_ends, int_ϕq)
                    sum(ζP_resids) + sum(ζMs_parfirst_resids)
                end, ϕcd_few)[1];  # semicolon required
                #
                isapprox(std(ζMs_parfirst_resids[1,1,:]), 0.1, rtol = 0.1) # site 1 parameter 1 
                isapprox(std(ζMs_parfirst_resids[1,:,:]), 0.1, rtol = 0.1) # parameter 1
                isapprox(std(ζMs_parfirst_resids[2,:,:]), 100.1, rtol = 0.1) # parameter 2
                () -> begin
                    CP.sample_ζresid_norm(
                    #@benchmark CP.sample_ζresid_norm(
                        approx, rng, itrain_sites, ϕc.Ms, ϕc.ϕq;
                        n_MC, cor_ends, int_ϕq)
                    #
                    CP.sample_ζresid_norm(
                    #@benchmark CP.sample_ζresid_norm(
                        approx, rng, itrain_sites, ϕcd.Ms, ϕcd.ϕq;
                        n_MC, cor_ends, int_ϕq)
                    #
                    ϕc_few = CA.ComponentVector(ϕc; Ms = ϕc.Ms[:,1:n_site_few]);
                    Zygote.gradient(ϕc -> begin
                    #@benchmark Zygote.gradient(ϕc -> begin # many small allocs
                        ζP_resids, ζMs_parfirst_resids, σ = CP.sample_ζresid_norm(
                            approx, rng, itrain_sites, ϕc.Ms, ϕc.ϕq;
                            n_MC, cor_ends, int_ϕq)
                        sum(ζP_resids) + sum(ζMs_parfirst_resids)
                    end, ϕc_few)[1]
                    Zygote.gradient(ϕc -> begin # many small allocs
                    #@benchmark Zygote.gradient(ϕc -> begin # many small allocs
                        ζP_resids, ζMs_parfirst_resids, σ = CP.sample_ζresid_norm(
                            approx, rng, itrain_sites, CA.getdata(ϕc.Ms), CA.getdata(ϕc.ϕq);
                            n_MC, cor_ends, int_ϕq)
                        sum(ζP_resids) + sum(ζMs_parfirst_resids)
                    end, ϕcd_few)[1]
                end

            end
        end
    end


    @testset "sample MeanHVIApproxMatSpec $(last(CP._val_value(scenario)))" begin
        approx_spec = MeanHVIApproxMatSpec()()
        test_sample_ζresid_norm(approx_spec)        
    end

    @testset "sample MeanUniScalingHVIApproxSpec $(last(CP._val_value(scenario)))" begin
        approx_spec = MeanUniScalingHVIApproxSpec()
        test_sample_ζresid_norm(approx_spec)        
    end

end

@testset "default scenario" begin
    scenario = Val((:default,))
    test_with_scenario(scenario)
end

@testset "sepvar" begin
    scenario = Val((:sepvar,))
    test_with_scenario(scenario)
end


@testset "noglobals scenario" begin
    scenario = Val((:no_globals,))
    test_with_scenario(scenario)
end
