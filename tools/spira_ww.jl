# ==============================================================================================
# spira_ww.jl -- Antarctic Winter Water in one profile, ported LINE FOR LINE from Spira et al.'s own code
# (github.com/theospira/WW_climatology: src/finalised/xx-vectorised_ww_algorithm–for_others_use.ipynb and
# functions/calculations.py:calc_mlp), the code behind Spira et al. (2024, JGR Oceans, doi:10.1029/2024JC021017).
#
#     include(joinpath(@__DIR__, "spira_ww.jl"))
#     w = spira_ww(ct, sa)            # ct, sa on SPIRA_PRES (10:2:400 dbar), NaN where missing, UNSMOOTHED
#     w.kind       :SS, :ML, :none (no WW), :deepmix (removed as deep mixing), :dry (no data in the top 40 dbar)
#     w.core, w.top, w.bottom, w.thickness, w.T, w.mlp      (dbar)
#
# Where this differs from tools/winter_water.jl (written earlier from the paper's flowchart), it follows the code:
#
#  0. Levels 10-400 dbar only, 2 dbar apart. CT and SA are smoothed by a Gaussian of sigma 4 levels (8 dbar),
#     scipy.ndimage.gaussian_filter1d(x, 4): kernel radius 16 levels, 'reflect' at the ends, and a NaN anywhere in the
#     kernel makes the result NaN (so a profile loses its last 32 dbar). Spira smooth in-situ temp and SP, then form CT
#     and SA; we smooth the file's CT and SA (the difference is the adiabatic correction, < 0.05 °C over 0-400 dbar).
#  1. MLD (calc_mlp): density from CT, SA at ~0 dbar (their gsw.rho(SA, CT, p/1000): effectively σ0), reference at
#     the first valid level, the first level from index 5 (20 dbar) on that differs by > 0.03 kg/m³, and then
#     mlp = (k + 5) * 2 with k counted from index 5. Their pressure axis starts at 10 dbar, not 0, so mlp is the
#     crossing pressure MINUS 10 dbar (reference effectively 10 dbar, search from 20). No crossing: mlp = 10.
#     Profiles whose first valid level is below 40 dbar (index > 15) are dropped (:dry).
#     SPIRA_MLD=paper uses the paper's text instead: mlp = the crossing pressure itself.
#  2. ml_t = mean CT over pres < mlp; inv = ml_t - CT over pres > mlp.
#  3. DEEP MIXING (removed before anything else): more than 90 % of the valid levels below the ML have |inv| < 0.25.
#  4. WW_SS candidates: at least one level below the ML colder than ml_t. Then, in order (each failure drops the
#     profile from WW_SS, and it falls through to step 5):
#       core = the coldest level of the WHOLE 10-400 dbar profile; core T <= 2; core <= 300
#       upper boundary: max |ΔT| over pres in (mlp, core), ΔT = T[k] - T[k-1] placed at pres[k] (xarray diff);
#                       if T there > 2, the level in (ub, core) closest to 2 °C
#       lower boundary: max ΔT (warming) over pres >= core; if T there > 2, the level in (core, lb) closest to 2 °C
#       lower boundary < 300; more than 10 levels below the ML colder than ml_t (tot_invs > 10)
#  5. WW_ML: every profile not deep-mixing and not WW_SS whose ml_t < 2: top 0, core mlp/2, bottom mlp,
#     thickness mlp, T ml_t. No depth limit (the flowchart's 300 m test is applied to WW_SS only in the code).
#  6. thickness = bottom - top. Everything stays in dbar (Spira convert to metres only when gridding: ~1 %).
# ==============================================================================================

using SeawaterPolynomials
using SeawaterPolynomials.TEOS10: TEOS10EquationOfState

const SPIRA_PRES  = collect(10.0:2.0:400.0)           # 196 levels, as their ds.sel(pres = slice(10, 400))
const SPIRA_EOS   = TEOS10EquationOfState()
const SPIRA_SIGMA = 4.0
const SPIRA_MLD   = get(ENV, "SPIRA_MLD", "code")      # "code" (their calc_mlp) or "paper"
SPIRA_MLD in ("code", "paper") || error("SPIRA_MLD must be code or paper, got $SPIRA_MLD")

"scipy.ndimage.gaussian_filter1d(x, σ) with mode 'reflect' and truncate 4: NaN anywhere in the kernel gives NaN."
function spira_gauss(x::AbstractVector{Float64}; σ = SPIRA_SIGMA)
    r = round(Int, 4σ + 0.5, RoundDown)               # int(truncate * sd + 0.5)
    w = [exp(-0.5 * (j / σ)^2) for j in -r:r]; w ./= sum(w)
    n = length(x)
    refl(i) = i < 1 ? (1 - i) : i > n ? (2n + 1 - i) : i   # 'reflect': (d c b a | a b c d | d c b a)
    out = similar(x)
    for i in 1:n
        s = 0.0
        for (m, j) in enumerate(-r:r)
            s += w[m] * x[clamp(refl(i + j), 1, n)]
        end
        out[i] = s                                     # NaN propagates through s
    end
    return out
end

spira_result(kind; mlp = NaN, T = NaN, core = NaN, top = NaN, bottom = NaN) =
    (; kind, mlp, T, core, top, bottom, thickness = bottom - top)

"""
    spira_ww(ct, sa; smooth = true)

Winter Water in one profile on SPIRA_PRES, Spira et al.'s code (see the header). `ct`, `sa` have NaN where missing.
"""
function spira_ww(ct0::AbstractVector, sa0::AbstractVector; smooth = true)
    p = SPIRA_PRES; n = length(p)
    length(ct0) == n == length(sa0) || error("spira_ww wants $n levels (10:2:400 dbar), got $(length(ct0))")
    ct = smooth ? spira_gauss(Float64.(ct0)) : Float64.(ct0)
    sa = smooth ? spira_gauss(Float64.(sa0)) : Float64.(sa0)
    ρ = [isfinite(ct[k]) && isfinite(sa[k]) ? SeawaterPolynomials.ρ′(ct[k], sa[k], 0.0, SPIRA_EOS) : NaN for k in 1:n]

    # 1. calc_mlp (0-based index arithmetic kept as in the code)
    first0 = something(findfirst(isfinite, ρ), 1) - 1        # isnull().argmin(): 0 if all valid or all NaN
    max(first0, 5) <= 15 || return spira_result(:dry)
    all(isnan, ρ) && return spira_result(:dry)
    ρref = ρ[first0 + 1]
    k = findfirst(i -> isfinite(ρ[i]) && abs(ρref - ρ[i]) > 0.03, 6:n)   # from index 5 (0-based)
    k0 = k === nothing ? 0 : k - 1                          # argmax of an all-False array is 0
    mlp = SPIRA_MLD == "code" ? (k0 + 5) * 2.0 : p[k0 + 6]

    # 2. mixed-layer temperature and the levels below it
    above = [i for i in 1:n if p[i] < mlp && isfinite(ct[i])]
    ml_t = isempty(above) ? NaN : sum(ct[above]) / length(above)
    below = [i for i in 1:n if p[i] > mlp && isfinite(ct[i])]
    inv = ml_t .- ct[below]

    # 3. deep mixing
    if !isempty(below) && isfinite(ml_t)
        100 * count(x -> abs(x) < 0.25, inv) / length(inv) > 90 && return spira_result(:deepmix; mlp, T = ml_t)
    end

    # 4. WW_SS
    ninv = count(>(0), inv)
    if ninv > 0
        valid = findall(isfinite, ct)
        kc = valid[argmin(ct[valid])]; Tc = ct[kc]; core = p[kc]
        ok = Tc <= 2 && core <= 300
        ub = NaN
        if ok   # upper boundary: max |ΔT| at pres in (mlp, core), ΔT placed at the deeper level
            cand = [i for i in 2:n if mlp < p[i] < core && isfinite(ct[i]) && isfinite(ct[i-1])]
            if isempty(cand)
                ok = false
            else
                ku = cand[argmax([abs(ct[i] - ct[i-1]) for i in cand])]
                ub = p[ku]
                if ct[ku] > 2
                    c2 = [i for i in 1:n if ub < p[i] < core && isfinite(ct[i])]
                    ub = isempty(c2) ? NaN : p[c2[argmin(abs.(ct[c2] .- 2))]]
                    ok = isfinite(ub)
                end
            end
        end
        lb = NaN
        if ok   # lower boundary: max ΔT (warming) at pres >= core
            cand = [i for i in 2:n if p[i] >= core && isfinite(ct[i]) && isfinite(ct[i-1])]
            if isempty(cand)
                ok = false
            else
                kl = cand[argmax([ct[i] - ct[i-1] for i in cand])]
                lb = p[kl]
                if ct[kl] > 2
                    c2 = [i for i in 1:n if core < p[i] < lb && isfinite(ct[i])]
                    lb = isempty(c2) ? NaN : p[c2[argmin(abs.(ct[c2] .- 2))]]
                end
                ok = isfinite(lb) && lb < 300
            end
        end
        ok = ok && ninv > 10
        ok && return spira_result(:SS; mlp, T = Tc, core, top = ub, bottom = lb)
    end

    # 5. WW_ML
    isfinite(ml_t) && ml_t < 2 && return spira_result(:ML; mlp, T = ml_t, core = mlp / 2, top = 0.0, bottom = mlp)
    return spira_result(:none; mlp, T = ml_t)
end

"""
A model or reanalysis column (cell centres `z`, metres positive DOWN, surface first; `kb` its deepest wet level) on
SPIRA_PRES by linear interpolation, NaN outside [z[1], z[kb]] and below `pdeep` (the matched profile's deepest valid
level). Depth in m is taken as pressure in dbar (~1 % at 400 m, the same order as Spira's own conversion).
"""
function to_spira_levels(v, z, kb; pdeep = Inf)
    out = fill(NaN, length(SPIRA_PRES))
    kb >= 2 || return out
    for (i, pp) in enumerate(SPIRA_PRES)
        (pp > pdeep || pp > z[kb]) && continue
        if pp <= z[1]
            out[i] = v[1]                                   # above the top centre: the top cell (well mixed)
            continue
        end
        k = searchsortedlast(view(z, 1:kb), pp)
        k >= kb && (out[i] = v[kb]; continue)
        f = (pp - z[k]) / (z[k+1] - z[k])
        out[i] = v[k] + f * (v[k+1] - v[k])
    end
    return out
end
