# run_registry.jl -- short run names and the long output prefixes they stand for.
#
# Run names used to stack every fix in the lineage (bsose_ggl_hj_pr207_icein_mitbulk_mar_iceobc2_ibobc_iceload_mitrheo).
# From 2026-12-03 a run is named <family>_<arm>: the family is a baseline, the arm the one thing it changes.
#
#   cpl   the coupled ClimaSeaIce baseline: B-SOSE nest, CATKE/GGL, Hammond & Jones runoff, PR #207 ice transport,
#         B-SOSE ice at start and at the open sides, MITgcm bulk over open water, inverse barometer and ice load
#         removed from the parent η (was bsose_ggl_hj_pr207_icein_mitbulk_mar_iceobc2_ibobc_iceload)
#   flx   the ocean-only run under B-SOSE's own surface fluxes, ice load removed (was bsose_ggl_hj_pr207_bsoseflux_iceload)
#   qfb   flx with the SST feedback on the heat flux (was ..._bsoseflux_iceload_qfb)
#
# A new run takes its short name as RUN_NAME and writes output/<short>/<short>_surface.nc etc. directly. Runs that
# already have output keep their long files, in output/<short>/ (tools/tidy_outputs.jl moves them there); run_file
# below takes either name, so every tool accepts the short one. Nothing is renamed. Add a line here for each new run
# (short == long for runs named this way).
#
#     include("src/run_registry.jl")

const RUN_REGISTRY = [
    # short                  long (output prefix)                                                         note
    # -- coupled ClimaSeaIce lineage --
    (short = "icevel",        long = "2Y_nested_bsose_ggl_hj_pr207_icevel",                                note = "first coupled GGL run"),
    (short = "catke_icevel",  long = "2Y_nested_bsose_catke_hj_pr207_icevel",                              note = "icevel with CATKE defaults"),
    (short = "mcphee",        long = "2Y_nested_bsose_ggl_hj_pr207_mcphee",                                note = "McPhee ice-ocean heat flux"),
    (short = "icein",         long = "2Y_nested_bsose_ggl_hj_pr207_icein",                                 note = "B-SOSE ice at start"),
    (short = "icein_k1e5",    long = "2Y_nested_bsose_ggl_hj_pr207_icein_k1e5",                            note = "icein, κz 1e-5"),
    (short = "mitbulk",       long = "bsose_ggl_hj_pr207_icein_mitbulk",                                   note = "Large & Yeager bulk over open water"),
    (short = "mitbulk_z",     long = "bsose_ggl_hj_pr207_icein_mitbulk_z",                                 note = "mitbulk with z-star"),
    (short = "mar",           long = "bsose_ggl_hj_pr207_icein_mitbulk_mar",                               note = "mitbulk + marginal-ice fixes"),
    (short = "iceobc",        long = "bsose_ggl_hj_pr207_icein_mitbulk_mar_iceobc",                        note = "ice open boundaries (halo zero bug)"),
    (short = "iceobc2",       long = "bsose_ggl_hj_pr207_icein_mitbulk_mar_iceobc2",                       note = "ice open boundaries, halo fixed"),
    (short = "iceobc2_mitconc", long = "bsose_ggl_hj_pr207_icein_mitbulk_mar_iceobc2_mitconc",             note = "iceobc2, MITgcm concentration"),
    (short = "ibobc",         long = "bsose_ggl_hj_pr207_icein_mitbulk_mar_iceobc2_ibobc",                 note = "inverse barometer removed from parent η"),
    (short = "ibobc_ealpha10", long = "bsose_ggl_hj_pr207_icein_mitbulk_mar_iceobc2_ibobc_ealpha10",       note = "ibobc, CATKE e-α 10"),
    (short = "ibobc_ealpha30", long = "bsose_ggl_hj_pr207_icein_mitbulk_mar_iceobc2_ibobc_ealpha30",       note = "ibobc, CATKE e-α 30"),
    (short = "cpl",           long = "bsose_ggl_hj_pr207_icein_mitbulk_mar_iceobc2_ibobc_iceload",         note = "BASELINE: ibobc + ice load removed"),
    (short = "cpl_mitrheo",   long = "bsose_ggl_hj_pr207_icein_mitbulk_mar_iceobc2_ibobc_iceload_mitrheo", note = "i156 rheology: P* 15e3, C* 15, no replacement pressure, 0.4 m/s clip"),
    (short = "cpl_mitaidrag", long = "bsose_ggl_hj_pr207_icein_mitbulk_mar_iceobc2_ibobc_iceload_mitaidrag", note = "i156 air-ice bulk: Cd 2e-3, Ch = Ce 1.75e-3"),
    (short = "cpl_turn17",    long = "cpl_turn17",                                                          note = "17° ice-ocean turning angle, ice and ocean"),
    (short = "cpl_turn17_ne6e6", long = "cpl_turn17_ne6e6",                                                 note = "cpl_turn17 on NumericalEarth 6e6d5389, Oceananigans 0.118.3, ClimaSeaIce 0.7.4"),
    (short = "cpl_hc05", long = "cpl_hc05",                                                                 note = "cpl_turn17_ne6e6 with ice_consolidation_thickness 0.5 m (MITgcm HO)"),
    (short = "cpl_melt", long = "cpl_melt",                                                                 note = "cpl_turn17_ne6e6 with Hibler's melt-area rule 1/(2h) (ClimaSeaIce has ℵ/(2h))"),
    (short = "cpl_mitmelt", long = "cpl_mitmelt",                                                           note = "cpl_melt with B-SOSE's ice-ocean heat flux (3.86e-5 m/s, whole cell) and shortwave through bare ice"),
    (short = "cpl_noslip", long = "cpl_noslip",                                                             note = "cpl_mitmelt with no-slip coasts for the sea ice (every earlier nested run was free slip, whatever it said)"),
    (short = "cpl_umix", long = "cpl_umix",                                                                 note = "cpl_noslip with CATKE's momentum mixing-length coefficients x 0.5 (tracers unchanged)"),
    (short = "cpl_rheo2", long = "cpl_rheo2",                                                               note = "cpl_noslip with i156's ice strength: P* 15e3, C* 15, IceStrength (no velocity clip)"),
    (short = "cpl_snowin", long = "cpl_snowin",                                                             note = "cpl_noslip with B-SOSE's snow at the start and at the open sides (every earlier coupled run started snowless)"),
    (short = "cpl_lead05", long = "cpl_lead05",                                                             note = "cpl_snowin with leads closing on h0 = 0.5 m, total growth (PanArctic; ClimaSeaIce has hc 0.05)"),
    (short = "cpl_mitlead", long = "cpl_mitlead",                                                           note = "cpl_snowin with MITgcm's lead closing: d(area) = frazil growth / 0.5 m (open water only)"),
    (short = "cpl_mitopen", long = "cpl_mitopen",                                                           note = "cpl_mitlead with MITgcm's open-water growth: air cooling beyond the piston heat becomes ice at once"),
    (short = "bsose_mwe", long = "bsose_mwe",                                                               note = "minimal comparison setup on B-SOSE's own grid: cpl_mitlead's physics in four src/ files, free-slip ice coasts, no B-SOSE snow"),
    (short = "bsose_num", long = "bsose_num",                                                               note = "bsose_mwe with B-SOSE's numerics: centred momentum, biharmonic + Leith, WENO3/upwind3 tracers, biharmonic diffusion, nu_z 1e-5, ivdc, rho0 1035, drag 0.002, dt 1200 s, i156 ice strength, Tf, albedos"),
    (short = "bsose_num_p27", long = "bsose_num_p27",                                                       note = "bsose_num with bsose_mwe's ice strength (P* 27500, C* 20, replacement pressure): the strength alone"),
    (short = "bsose_mitice", long = "bsose_mitice",                                                         note = "bsose_num with B-SOSE's own sea ice: the MITgcm checkpoint68u seaice + EXF port (src/MITgcmSeaIce) computes every ocean surface flux"),
    (short = "mitice_5day", long = "mitice_5day", note = "mitice_del with B-SOSE's 5-day parent (T, S, u, v, η on the open sides, the relaxation band and the initial state) in place of the monthly one"),
    (short = "mitice_del", long = "mitice_del",                                                             note = "bsose_mitice with the 3 m cap's cut DELETED (no fresh water, salt or heat), as B-SOSE i156's ice budget shows"),
    (short = "cpl_icenudge", long = "cpl_icenudge",                                                         note = "DIAGNOSTIC: cpl_melt with the sea ice relaxed to B-SOSE's 5-day SIarea/SIheff (1 day), salt-consistent"),
    # -- B-SOSE surface-flux (ocean-only) lineage --
    (short = "flx0",          long = "bsose_ggl_hj_pr207_bsoseflux",                                       note = "B-SOSE surface fluxes, ice load in η"),
    (short = "flx0_faces",    long = "bsose_ggl_hj_pr207_bsoseflux_faces",                                 note = "flx0 with face fluxes"),
    (short = "flx0_nobg",     long = "bsose_ggl_hj_pr207_bsoseflux_nobg",                                  note = "flx0, no background diffusivity"),
    (short = "flx0_ealpha30", long = "bsose_ggl_hj_pr207_bsoseflux_ealpha30",                              note = "flx0, CATKE e-α 30"),
    (short = "flx",           long = "bsose_ggl_hj_pr207_bsoseflux_iceload",                               note = "BASELINE: B-SOSE fluxes, ice load removed"),
    (short = "flx_ealpha10",  long = "bsose_ggl_hj_pr207_bsoseflux_iceload_ealpha10",                      note = "flx, CATKE e-α 10"),
    (short = "flx_ne711",     long = "bsose_ggl_hj_pr207_bsoseflux_iceload_ne711",                         note = "flx on NumericalEarth 711"),
    (short = "qfb",           long = "bsose_ggl_hj_pr207_bsoseflux_iceload_qfb",                           note = "BASELINE: flx + SST heat-flux feedback"),
    (short = "qfb_bih",       long = "bsose_ggl_hj_pr207_bsoseflux_iceload_qfb_bih",                       note = "qfb, biharmonic 1e8"),
    (short = "qfb_ealpha10",  long = "bsose_ggl_hj_pr207_bsoseflux_iceload_qfb_ealpha10",                  note = "qfb, CATKE e-α 10"),
    (short = "qfb_npin",      long = "bsose_ggl_hj_pr207_bsoseflux_iceload_qfb_npin",                      note = "qfb, north-face transport pin"),
    (short = "qfb_nuz5",      long = "bsose_ggl_hj_pr207_bsoseflux_iceload_qfb_nuz5",                      note = "qfb, νz 1e-5"),
    (short = "qfb_ocmain",    long = "bsose_ggl_hj_pr207_bsoseflux_iceload_qfb_ocmain",                    note = "qfb on Oceananigans main"),
]

# The files a run writes: <prefix>_<suffix>.nc (examples/*.jl, 2026-12-03).
const RUN_OUTPUT_SUFFIXES = ["surface", "midlon", "free_surface", "surface_fluxes", "eke", "sea_ice", "sea_ice_fluxes",
                             "faces", "z105", "z200"]

let shorts = [r.short for r in RUN_REGISTRY], longs = [r.long for r in RUN_REGISTRY]
    allunique(shorts) || error("run_registry.jl: a short name is used twice")
    allunique(longs)  || error("run_registry.jl: a long name is listed twice")
end

"The output prefix for `name`: the long name of a registered short name, else `name` itself."
run_prefix(name) = (i = findfirst(r -> r.short == name, RUN_REGISTRY); isnothing(i) ? name : RUN_REGISTRY[i].long)

"The short name for `name`: the short name of a registered long name, else `name` itself."
run_short(name) = (i = findfirst(r -> r.long == name, RUN_REGISTRY); isnothing(i) ? name : RUN_REGISTRY[i].short)

# Where run output lives (2026-12-15): one folder per run, named by its short name, under output/:
#
#     output/cpl_noslip/cpl_noslip_surface.nc
#     output/cpl/bsose_ggl_hj_pr207_icein_mitbulk_mar_iceobc2_ibobc_iceload_surface.nc   (old runs keep their long files)
#
# Run scripts write into run_dir(RUN_NAME); tools find a file with run_file(run, "surface"), which takes a short or a
# long name and also looks where files used to be (the repo root, or DIR), so a run not yet moved by
# tools/tidy_outputs.jl, or one still running from an older script, is still found.
const RUN_OUTPUT_ROOT = "output"

"The folder holding run `name`'s files under `root`: output/<short name>/."
run_dir(name; root = ".") = joinpath(root, RUN_OUTPUT_ROOT, run_short(name))

"""
    run_file(name, kind; dir = ".")

The path of run `name`'s `<prefix>_<kind>.nc` (kind "surface", "eke", "sea_ice", ...), `name` short or long. Looks in
`dir`/output/<short>/, then in `dir` itself (old layout, or DIR pointed at a run folder). A file found nowhere gets
its output/ path, so a missing-file message names the place it should be.
"""
function run_file(name, kind; dir = ".")
    prefix = run_prefix(name)
    candidates = (joinpath(run_dir(name; root = dir), "$(prefix)_$(kind).nc"),
                  joinpath(dir, "$(prefix)_$(kind).nc"),
                  joinpath(dir, "$(name)_$(kind).nc"))
    i = findfirst(isfile, candidates)
    return isnothing(i) ? first(candidates) : candidates[i]
end
