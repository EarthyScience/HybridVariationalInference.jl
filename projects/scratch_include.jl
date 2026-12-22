# @model function f_resid(y, ::Type{T} = Float64; pbm, θP_true, θIs_true, xP, datarow_valid, σ_o, prior_resP, prior_resMs, helpers_channel) where T
#     n_obs, n_site = size(y)
#     n_θP = length(θP_true)
#     n_θI = size(θIs_true, 1)
#     rP ~ prior_resP #filldist(prior_res, n_θP)
#     rMs ~ prior_resMs
#     with_channel_element(helpers_channel) do el_dc
#         # rather than providing reshape to pbm, construct arrays and copy to 
#         # θsP = Matrix{T}(undef, size(θP_true,1), 1)
#         # θsIs = Array{T}(undef, size(θIs_true,1), 1, size(θIs_true,2))
#         # y_pred = Array{T}(undef, n_obs, 1, n_site)
#         local el, θsP, θsIs, y_pred
#         el = map(x -> PAT.get_tmp(x, rP), el_dc)
#         (; θsP, θsIs, y_pred) = el
#         @assert size(y_pred) == (n_obs, 1, n_site)
#         @view(θsP[:,1]) .= CA.getdata(θP_true) .* rP
#         @view(θsIs[:,1,:]) .= CA.getdata(θIs_true) .* rMs
#         for j in 1:n_site
#             HVI.apply_model!(view(y_pred, :, :, j), pbm, θsP, 
#                 @view(θsIs[:,:,j]), @view(xP[:, j], @view(datarow_valid[:, j])))
#         end
#         for i_obs in 1:n_obs
#             y[i_obs, :] ~ MvNormal(view(y_pred, i_obs, 1, :), σ_o[i_obs]) # single value σ instead of variance
#         end
#         y_pred
#     end
# end

@model function f_resid_agg(y, ::Type{T} = Float64; pbm, θP_true, θIs_true, xP, datarow_valid, σ_o, prior_resP, prior_resM, helpers_channel) where T
    n_obs, n_site = size(y)
    n_θP = length(θP_true)
    n_θI = size(θIs_true, 1)
    rP ~ prior_resP #filldist(prior_res, n_θP)
    rM ~ prior_resM
    with_channel_element(helpers_channel) do el_dc
        # rather than providing reshape to pbm, construct arrays and copy to 
        # θsP = Matrix{T}(undef, size(θP_true,1), 1)
        # θsIs = Array{T}(undef, size(θIs_true,1), 1, size(θIs_true,2))
        # y_pred = Array{T}(undef, n_obs, 1, n_site)
        local el, θsP, θsIs, y_pred
        el = map(x -> PAT.get_tmp(x, rP), el_dc)
        (; θsP, θsIs, y_pred) = el
        @assert size(y_pred) == (n_obs, 1, n_site)
        @view(θsP[:,1]) .= CA.getdata(θP_true) .* rP
        @view(θsIs[:,1,:]) .= CA.getdata(θIs_true) .* rM
        # θP = reshape(CA.getdata(θP_true) .* exp.(rP), size(θP_true,1), 1)
        # θIs = reshape(CA.getdata(θIs_true) .* exp.(rMs), size(θIs_true,1), 1, size(θIs_true,2))
        # rP = Matrix{T}(undef, n_θP, 1)
        # rP[:,1] ~ prior_resP #filldist(prior_res, n_θP)
        # rMs = Array{T}(undef, n_θI, 1, n_site)
        # rMs[:,1,:] ~ prior_resMs #filldist(prior_res, n_θI, n_site) # single matrix-valued variable
        # θP = CA.getdata(θP_true) .* exp.(rP)
        # θIs = reshape(CA.getdata(θIs_true), size(θIs_true,1),1,:) .* exp.(rMs)
        for j in 1:n_site
            HVI.apply_model!(view(y_pred, :, :, j), pbm, 
                θsP, @view(θsIs[:,:,j]), @view(xP[:, j]), @view(datarow_valid[:, j]))
        end
        for i_obs in 1:n_obs
            y[i_obs, :] ~ MvNormal(view(y_pred, i_obs, 1, :), σ_o[i_obs]) # single value σ instead of variance
        end
        y_pred
    end
end

# provide a prior around true values
@model function fsitesζ_flat(y, ::Type{T} = Float64; pbm, xP, datarow_valid, σ_o, prior_ζP, prior_ζIs, helpers_channel) where {T}
    n_obs, n_site = size(y)
    # ζP = rand(prior_ζP)
    # ζIs = rand(prior_ζIs)
    ζP ~ prior_ζP 
    ζIs ~ prior_ζIs
    with_channel_element(helpers_channel) do el_dc
        local el, θsP, θsIs, y_pred
        el = map(x -> PAT.get_tmp(x, ζP), el_dc)
        (; θsP, θsIs, y_pred) = el
        @assert size(y_pred) == (n_obs, 1, n_site)
        @view(θsP[:,1]) .= exp.(ζP)
        @view(θsIs[:,1,:]) .= exp.(ζIs)
        for j in 1:n_site
            HVI.apply_model!(view(y_pred, :, :, j), pbm, 
                θsP, @view(θsIs[:,:,j]), @view(xP[:, j]), @view(datarow_valid[:, j]))
        end
        for i_obs in 1:n_obs
            y[i_obs, :] ~ MvNormal(view(y_pred, i_obs, 1, :), σ_o[i_obs]) # single value σ instead of variance
        end
        y_pred
    end
end

@model function fsitesζ(y, ::Type{T} = Float64; pbm, xP, datarow_valid, σ_o, prior_ζP, prior_ζIs, helpers_channel) where {T}
    n_obs, n_site = size(y)
    # ζP = rand(prior_ζP)
    # ζIs = rand(prior_ζIs)
    ζP ~ prior_ζP 
    ζIs ~ prior_ζIs
    with_channel_element(helpers_channel) do el_dc
        local el, θsP, θsIs, y_pred
        el = map(x -> PAT.get_tmp(x, ζP), el_dc)
        (; θsP, θsIs, y_pred) = el
        @assert size(y_pred) == (n_obs, 1, n_site)
        @view(θsP[:,1]) .= exp.(ζP)
        @view(θsIs[:,1,:]) .= exp.(ζIs)
        for j in 1:n_site
            HVI.apply_model!(view(y_pred, :, :, j), pbm,
                θsP, @view(θsIs[:,:,j]), @view(xP[:, j]), @view(datarow_valid[:, j]))
        end
        for i_obs in 1:n_obs
            y[i_obs, :] ~ MvNormal(view(y_pred, i_obs, 1, :), σ_o[i_obs]) # single value σ instead of variance
        end
        # account for the exp
        Turing.@addlogprob! (+sum(ζP) +sum(ζIs))
        y_pred
    end
end

@model function fsitesζ2(y, ::Type{T} = Float64; pbm, xP, datarow_valid, σ_o, prior_ζP, prior_ζIs, helpers_channel) where {T}
    n_obs, n_indiv = size(y)
    # ζP = rand(prior_ζP)
    # ζIs = rand(prior_ζIs)
    ζP ~ prior_ζP 
    ζIs ~ prior_ζIs
    with_channel_element(helpers_channel) do el_dc
        local el, θsP, θsIs, y_pred
        el = map(x -> PAT.get_tmp(x, ζP), el_dc)
        (; θsP, θsIs, y_pred) = el
        @assert size(y_pred) == (n_obs, 1, n_indiv)
        @view(θsP[:,1]) .= exp.(ζP)
        @view(θsIs[:,1,:]) .= exp.(ζIs)
        for j in 1:n_indiv
            HVI.apply_model!(view(y_pred, :, :, j), pbm, 
                θsP, @view(θsIs[:,:,j]), @view(xP[:, j]), @view(datarow_valid[:, j]))
        end
        for i_obs in 1:n_obs
            y[i_obs, :] ~ MvNormal(view(y_pred, i_obs, 1, :), σ_o[i_obs]) # single value σ instead of variance
        end
        # account for the exp
        Turing.@addlogprob! (+sum(ζP) +sum(ζIs)/n_indiv)
        y_pred
    end
end


@model function fsitesθ(y, ::Type{T} = Float64; pbm, xP, datarow_valid, σ_o, prior_θP, prior_θIs, helpers_channel) where {T}
    n_obs, n_site = size(y)
    θP ~ prior_θP 
    θIs ~ prior_θIs
    with_channel_element(helpers_channel) do el_dc
        local el, θsP, θsIs, y_pred
        el = map(x -> PAT.get_tmp(x, θP), el_dc)
        (; θsP, θsIs, y_pred) = el
        @assert size(y_pred) == (n_obs, 1, n_site)
        @view(θsP[:,1]) .= θP
        @view(θsIs[:,1,:]) .= θIs
        for j in 1:n_site
            HVI.apply_model!(view(y_pred, :, :, j), pbm, 
                θsP, @view(θsIs[:,:,j]), @view(xP[:, j]), @view(datarow_valid[:, j]),)
        end
        for i_obs in 1:n_obs
            y[i_obs, :] ~ MvNormal(view(y_pred, i_obs, 1, :), σ_o[i_obs]) # single value σ instead of variance
        end
        y_pred
    end
end






function merge_chains(chn)
    n_chain_ = FlexiChains.nchains(chn)
    vcat((chn[chain=i] for i in 1:n_chain_)...)
end

function cut2Ms(chn)
    n_θP = length(chn[@vn(θP), chain=1, iter=1])
    n_θI = length(chn[@vn(θIs[:,1]), chain=1, iter=1])
    keysP = [Symbol("θP[$i]") for i in 1:n_θP]
    keysM = [Symbol("θP[$i,$j]") for i in 1:n_θI for j in 1:2]
    cut2Ms(chn,keysP, keysM)
end

# offset_chains = n_train picks the ichains after the chains of the training dataset
#   but named still as ichains
function cut2Ms(chn, keysP, keysM; ichains=1:2, offset_chains=0)
    n_θP = length(chn[@vn(θP), chain=1, iter=1])
    n_θI = length(chn[@vn(θIs[:,1]), chain=1, iter=1])
    ich = offset_chains .+ ichains
    chn12 = if FlexiChains.Parameter(@vn(θP)) ∈ [keys(chn)...]
        #chn[[@vn(θP), @vn(θIs[:,1]), @vn(θIs[:,2])]]
        #chn[[@vn(θP[1]), @vn(θIs[1,1]), @vn(θIs[2,1]), @vn(θIs[1,2]), @vn(θIs[2,2])]]
        n_indiv_chn = size(chn[@vn(θIs), iter=1, chain=1],2)
        if offset_chains >= n_indiv_chn
            ich = 1:0
            ichains = 1:0
        end
        chn12_θ = chn[vcat([@varname(θP[i]) for i in 1:n_θP],
         ([@varname(θIs[i,j]) for i in 1:n_θI] for j in ich)...
        #  [@varname(θIs[i,1]) for i in 1:n_θI], 
        #  [@varname(θIs[i,2]) for i in 1:n_θI])
         )]
        g(s) = Dict(
            (@varname(θP[i]) => keysP[i] for i in 1:n_θP)...,
            (@varname(θIs[i, j]) => Symbol("$(keysM[i])_$(j - offset_chains)") for i in 1:n_θI for j in ich)...,
        )[s]    
        FlexiChains.map_parameters(g, chn12_θ)
    elseif FlexiChains.Parameter(@vn(rP)) ∈ [keys(chn)...]
        chn[[@vn(rP), @vn(rMs[:,1]), @vn(rMs[:,2])]]
        #chn[vcat([@varname(rP[i]) for i in 1:n_θP], [@varname(rMs[i,1]) for i in 1:n_θI], [@varname(rMs[i,2]) for i in 1:n_θI])]
    elseif FlexiChains.Parameter(@vn(ζP)) ∈ [keys(chn)...]
        chn[[@vn(ζP), @vn(ζIs[:,1]), @vn(ζIs[:,2])]]
        #chn[vcat([@varname(ζP[i]) for i in 1:n_θP], [@varname(ζIs[i,1]) for i in 1:n_θI], [@varname(ζIs[i,2]) for i in 1:n_θI])]
    else
        error("neither rP, nor ζP, nor θP among chain parameters")
    end
end

function compute_θchain(chn)
    if FlexiChains.Parameter(@vn(rP)) ∈ keys(chn)
        FlexiChains.transform_values(chn,
            @vn(rP) => (rP -> θP_true .* rP) => @vn(θP),
            @vn(rMs) => (rMs -> θIs_true .* rMs) => @vn(θIs),
        )    
    elseif FlexiChains.Parameter(@vn(ζP)) ∈ keys(chn)
        FlexiChains.transform_values(chn,
            @vn(ζP) => (x -> exp.(x)) => @vn(θP),
            @vn(ζIs) => (x -> exp.(x)) => @vn(θIs),
        )
    elseif FlexiChains.Parameter(@vn(θP)) ∈ keys(chn)
        chn
    else
        error("neither rP, nor ζP, nor θP among chain parameters")
    end
end


