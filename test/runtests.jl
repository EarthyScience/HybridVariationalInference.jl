using Test, SafeTestsets
import Logging, LoggingExtras as LE
warn2error_logger = LE.TransformerLogger(LE.global_logger()) do log
    return log.level === Logging.Warn ?  merge(log, (; level=Logging.Error)) : log
end

() -> begin
    #@usingany ReferenceRevision
    refmain = open_process(rev = "main")
    refmain = open_process(rev = "main", instantiate = true)
    refmain.eval(:(using CommonSolve))
    refmain = open_process(rev = "main", instantiate = true)
    close(refmain)
end

() -> begin # display warn not only first time and with stacktrace
    struct AlwaysWarnLogger <: Logging.AbstractLogger
        inner::Logging.AbstractLogger
    end

    Logging.min_enabled_level(l::AlwaysWarnLogger) = Logging.Debug
    Logging.catch_exceptions(l::AlwaysWarnLogger) = false

    # This is the key method - returning true always bypasses deduplication
    Logging.shouldlog(l::AlwaysWarnLogger, level, _module, group, id) = true

    function Logging.handle_message(l::AlwaysWarnLogger, level, message, _module, group, id, file, line; kwargs...)
        # Handle with the inner logger
        Logging.handle_message(l.inner, level, message, _module, group, id, file, line; kwargs...)
        # Print stack trace for warnings
        if level == Logging.Warn
            println("\n=== Stack trace for warning: \"$message\" ===")
            for frame in stacktrace()
                println("  ", frame)
            end
            println("=== End stack trace ===\n")
        end
    end

    Logging.global_logger(AlwaysWarnLogger(Logging.global_logger()))
end
const GROUP = get(ENV, "GROUP", "All") # defined in in CI.yml

@time begin
    if GROUP == "All" || GROUP == "Basic"
        () -> begin
            LE.with_logger(warn2error_logger) do
                @safetestset "bijectors_utils" include("test/test_bijectors_utils.jl")
                @safetestset "util_ca" include("test/test_util_ca.jl")
                @safetestset "ComponentArrayInterpreter" include("test/test_ComponentArrayInterpreter.jl")
                #@safetestset "PBMApplicator" include("test/test_PBMApplicator.jl")
                @safetestset "ModelApplicator" include("test/test_ModelApplicator.jl")
                @safetestset "gencovar" include("test/test_gencovar.jl")
                @safetestset "logden_normal" include("test/test_logden_normal.jl")
                @safetestset "doubleMM" include("test/test_doubleMM.jl")
                @safetestset "cholesky_structure" include("test/test_cholesky_structure.jl")
                @safetestset "Flux" include("test/test_Flux.jl")
                @safetestset "Lux" include("test/test_Lux.jl")
                @safetestset "missingdriver" include("test/test_missingdriver.jl")

                @safetestset "BMApplicatorMC" include("test/test_PBMApplicatorMC.jl")
                @safetestset "test_VcatVecViews" include("test/test_VcatVecViews.jl")
                @safetestset "util" include("test/test_util.jl")
                @safetestset "elbo_sites" include("test/test_elbo_site.jl")
                @safetestset "elbo_sites_doubleMM" include("test/test_elbo_site_doubleMM.jl")
            end
        end


        @time @safetestset "test_bijectors_utils" include("test_bijectors_utils.jl")
        @time @safetestset "test_util_ca" include("test_util_ca.jl")
        @time @safetestset "test_ComponentArrayInterpreter" include("test_ComponentArrayInterpreter.jl")
        #@time @safetestset "test_PBMApplicator" include("test_PBMApplicator.jl")
        @time @safetestset "test_ModelApplicator" include("test_ModelApplicator.jl")
        @time @safetestset "test_gencovar" include("test_gencovar.jl")
        @time @safetestset "test_logden_normal" include("test_logden_normal.jl")
        @time @safetestset "test_doubleMM" include("test_doubleMM.jl")
        @time @safetestset "test_cholesky_structure" include("test_cholesky_structure.jl")
        @time @safetestset "test_Flux" include("test_Flux.jl")
        @time @safetestset "test_Lux" include("test_Lux.jl")
        @time @safetestset "test_missingdriver" include("test_missingdriver.jl")

        @time @safetestset "BMApplicatorMC" include("test_PBMApplicatorMC.jl")
        @time @safetestset "test_VcatVecViews" include("test_VcatVecViews.jl")
        @time @safetestset "util" include("test_util.jl")
        @time @safetestset "elbo_sites" include("test_elbo_site.jl")
        @time @safetestset "elbo_sites_doubleMM" include("test_elbo_site_doubleMM.jl")
    end

    () -> begin
        #@safetestset "test" include("test/test_RRuleMonitor.jl")
        @time @safetestset "test_RRuleMonitor" include("test_RRuleMonitor.jl")
        #@safetestset "test" include("test/test_util_gpu.jl")
        @time @safetestset "test_util_gpu" include("test_util_gpu.jl")
        #@safetestset "test" include("test/test_RandomEffects.jl")
        @time @safetestset "test_RandomEffects" include("test_RandomEffects.jl")
        #@safetestset "test" include("test/test_SimpleChains.jl")
        @time @safetestset "test_SimpleChains" include("test_SimpleChains.jl")
        #@safetestset "test" include("test/test_sample_zeta.jl")
        @time @safetestset "test_sample_zeta" include("test_sample_zeta.jl")
        #@safetestset "test" include("test/test_init_unc.jl")
        @time @safetestset "test_elbo" include("test_init_unc.jl")
        #@safetestset "test" include("test/test_elbo.jl")
        @time @safetestset "test_elbo" include("test_elbo.jl")
        #
        #
        # tests that need fixing (but should not be commented) at the end:
        #@safetestset "test" include("test/test_HybridProblem.jl")
        @time @safetestset "test_HybridProblem" include("test_HybridProblem.jl")
    end
end

@time begin
    if GROUP == "All" || GROUP == "Aqua"
        #@safetestset "test" include("test/test_aqua.jl")
        if VersionNumber("1.11.2") <= VERSION < VersionNumber("1.12")
            #@safetestset "test" include("test/test_aqua.jl")
            @time @safetestset "test_aqua" include("test_aqua.jl")
        end
    end
end


