# SOWinWaRP nested in B-SOSE ON B-SOSE'S OWN GRID: cpl_mitlead on i156's latitudes. Run name cpl_bsgrid (src/run_registry.jl).
#
# _BSGRID (2026-12-28): examples/cpl_mitlead.jl (the coupled control from 2026-12-18) with ONE change, the grid. Our
# nests were uniform 1/6° in latitude (360 x 150); B-SOSE i156 is 1/6° in longitude and Mercator in latitude
# (Δφ = cos φ / 6: 0.057° at 70S to 0.117° at 45S, square cells of 6.3 to 13.1 km). Here the nest takes i156's own
# latitude faces (src/bsose_native_grid.jl: YG of the monthly Vvel file, checked against YC), so child and parent
# share every cell: 360 x ~293 x 52, the box edges snapped to the B-SOSE faces nearest 70S and 45S.
# WHAT COMES OVER CELL FOR CELL, with no regridding: the bathymetry (i156 Depth, one B-SOSE row per row, 10 m minimum;
# the 1-3-row gather and its half-wet rule are gone), the initial state, the boundary bands, the initial and boundary
# ice and snow, the ice load in the parent η. The rest follows the grid: the inverse barometer's ERA5 lookup, the
# Hammond & Jones field (coastal_freshwater_hj_bsgrid.nc, GRID=bsose tools/hammond_jones_freshwater.jl, spread within
# the same 1° of arc), cell areas, and the logs. Unchanged: longitudes, the 52 levels, the physics, the forcing.
# RELAXATION BAND: NumericalEarth sizes its bands in cells of the FINEST spacing (cells_spanning: 2/3° / 0.057° = 12
# cells), so this script passes relaxation_width = 4 and bathymetry_blend_width = 2, the cells cpl_mitlead had.
# West and east sides keep 2/3° (4 x 1/6° of longitude); the north band is 4 x 0.117° = 0.47° of latitude (52 km
# against 74 km), as B-SOSE's own 4 rows there. The bathymetry blend is a no-op (the parent's seafloor IS ours).
# WHY: a ground comparison with B-SOSE: same cells, same coastline, same partial-cell depths; the remaining
# differences are the model's. In the south the rows are 2-3x finer than ours (70-65S: 0.06° against 0.17°), which
# also resolves the shelf, the slope current and the coastal polynyas better: expect changes there that are
# resolution, not physics. Cost ~2x cpl_mitlead per step (~1.95x the cells); Δt is vertical-CFL limited and the
# smallest Δx (6.3 km at 70S, longitude) is unchanged, so the step should not shorten.
# Checked at start: the faces bracket B-SOSE's centres at their midpoints; Oceananigans' centres equal B-SOSE's YC;
# the bathymetry, the ice and the ice load find B-SOSE's columns and rows exactly; the bands are 4 cells.
# Read: the scorecard against cpl_mitlead; tools/compare_bathymetry, compare_pair; tools that assumed 1/6° latitude
# (see the commit) read the files' own coordinates or need GRID-aware versions.
# ONE YEAR, 2014-03-02 to 2015-03-02, against cpl_mitlead.
#
# The run it copies (cpl_mitlead's header):
#
# SOWinWaRP nested in B-SOSE: cpl_snowin with MITgcm's lead-closing rule (HO = 0.5 m on open-water growth). Run name cpl_mitlead (src/run_registry.jl).
#
# _MITLEAD (2026-12-17): examples/cpl_snowin.jl with ONE change, MITgcm's area gain on freezing:
#   ∂ℵ = (1 - ℵ)/hᶜ ∂𝓋 (hᶜ = 0.05 m, whole cell)  ->  ∂ℵ = G/HO, HO = 0.5 m, G the open-water (frazil) growth per
#   cell (seaice_growth.F PART 4, SEAICE_areaGainFormula 1, i156 defaults); area loss min(0, ∂𝓋 - G)/(2h) (Hibler).
# ~30x slower lead closing than now. hᶜ (consolidation) unchanged. The layered thermodynamics kernel is regenerated
# with the coupler's frazil field as an argument: src/clima_sea_ice_lead_closing.jl with LEAD_CLOSING = :open_water.
# Checked: the run stops at start unless the frazil field matches the ice grid and the ice has slab snow, and at the
# first daily log unless the regenerated kernel ran. Sibling arm: cpl_lead05 (h₀ 0.5 on total growth).
# WHY: ClimaSeaIce closes leads as if new ice were 5 cm thick (hᶜ = 0.05) and counts ALL growth, under the pack too;
# MITgcm (B-SOSE) uses HO = 0.5 m on open-water growth only. In 70-65S winter (cpl_snowin JJA: ~6.7 mm/day, ℵ 0.94,
# frazil ~35 % of it) leads e-fold in ~1 week here against ~7 months under MITgcm's rule. Coast ℵ: run 0.93, B-SOSE
# 0.84, NSIDC ~0.82; strength goes as exp(-20(1 - ℵ)), so the run's coastal pack is several times stronger, and
# its lead growth (brine) is set by too little open water. Levers that moved the model were missing code paths, not
# parameters (memory: levers ranked by effect); this is one. cpl_hc05 changed hᶜ itself, which also switches the
# consolidated-ice surface solve, so it was not a test of lead closing.
# Expect: winter ℵ in 70-65S and at the coast down toward B-SOSE's, the same volume on less area (thicker ice), a
# weaker coastal pack; more open water means more lead growth and brine; the Apr-Jun freeze-up may advance slower
# (new ice starts 0.5 m thick). Watch 65S export, coastal growth, coast dS, 65-60S dT, extent/IIEE Apr-Jun.
# Read: the scorecard, tools/ice_growth_check.jl cpl_snowin cpl_mitlead, ice_growth_budget, ice_meridional_transport,
# compare_ice_state (cpl_snowin vs cpl_mitlead).
# ONE YEAR, 2014-03-02 to 2015-03-02, against cpl_snowin.
#
# The run it copies (cpl_snowin's header):
# SOWinWaRP nested in B-SOSE: cpl_noslip with B-SOSE's snow on the sea ice. Run name cpl_snowin (src/run_registry.jl).
#
# _SNOWIN (2026-12-17): examples/cpl_noslip.jl with ONE change, the sea ice's SNOW:
#   1. it STARTS from B-SOSE's snow (every coupled run so far started with none: only h and ℵ were set);
#   2. ice entering at the open sides carries B-SOSE's snow. ClimaSeaIce 0.7.4 builds the snow field with DEFAULT
#      boundary conditions (sea_ice_model.jl: Field{Center, Center, Nothing}(grid), none passed), so no snow boundary
#      condition reaches it, NumericalEarth's zero included: its halo copies the edge cell (zero gradient), and inflowing
#      ice has always carried the edge cell's own snow (none at the start). So every SNOW_EDGE_EVERY iterations the edge
#      cell of each open side gets B-SOSE's snow-to-ice ratio times the run's own h there (set_snow_edges! below).
# B-SOSE's snow: hs (per ice area, as ClimaSeaIce's h) = r × h, with h = SIheff/SIarea the 5-day thickness the ice
# already uses and r = SIhsnow/SIheff, B-SOSE's monthly snow-to-ice volume ratio. Each month's SIheff and SIhsnow are
# regridded as the ice is, r is formed where the regridded SIheff > 1 cm (else 0, capped at SNOW_RATIO_MAX) and
# put at the month's centre, then taken linear in time to each 5-day date. Monthly because the 5-day SIhsnow files are
# not on PACE; the ratio keeps the snow where the 5-day ice is.
# WHY: tools/ice_growth_check.jl (cpl_noslip, 2014): Mar-Jun coast snow 35-55 % of B-SOSE's, the insulating thickness
# h + (kᵢ/kₛ) hs about half (coast 1.07-1.83 m vs 2.16-3.35). Conduction goes as 1/that, so autumn growth runs fast:
# ~4-6 W/m² more per ice area in 70-65S, ~60-80 km³ Apr-Jun, about a quarter of the band's surplus (the run's 70-65S
# ice overshoots B-SOSE's by ~25 % Aug-Nov, and drift ships the excess north across 65S: +414 km³ Jun-Oct against
# B-SOSE's -121). By Aug-Oct the 70-65S snow matches B-SOSE's: snowfall itself is fine.
# Expect: Mar-Jul growth and h·ℵ at the coast and 70-65S down; the Aug-Nov overshoot and 65S export smaller; winter
# coast salinity lower. Unchanged: lead/open-water growth ("frazil"), the loose 65-60S pack and its snow deficit (that
# ice forms fresh each year).
# Read: tools/ice_growth_check.jl cpl_noslip cpl_snowin (snow, insulating thickness), ice_growth_budget,
# ice_meridional_transport, the scorecard.
# Checked: the run stops if the start snow is zero, or if set_snow_edges! has not run by the first daily log.
# ONE YEAR, 2014-03-02 to 2015-03-02, against cpl_noslip.
#
# The run it copies (cpl_noslip's header):
# SOWinWaRP nested in B-SOSE: cpl_mitmelt with no-slip coasts for the sea ice. Run name cpl_noslip (src/run_registry.jl).
#
# _NOSLIP (2026-12-15): examples/cpl_mitmelt.jl with ONE change, the sea ice's velocity condition on the coast.
# WHY: compare_ice_state (cpl_melt, cpl_mitmelt, cpl_icenudge): in winter the ice is too THIN right against the coast and
# too THICK in a band at 65-66S, and the coastal ice stream is too slow, too weakly westward and too northward (70-65S v
# 2.0 vs B-SOSE 0.2 cm/s in Sep), whatever the thickness (cpl_icenudge has the same drift). The user's choice: no-slip.
# FOUND WHILE WRITING IT: every nested run so far had FREE-slip coasts whatever lateral_boundary_condition said.
# NumericalEarth 6e6d5389's sea_ice_simulation does merge(velocity_bcs, boundary_conditions), and nested_sea_ice_simulation
# hands it its own u, v FieldBoundaryConditions (the open sides) with no immersed condition, which replace the ones
# lateral_boundary_condition built; ClimaSeaIce then reads the default immersed condition as FreeSlip
# (Rheologies/lateral_boundary_conditions.jl). So :no_slip is passed here as the caller's boundary_conditions, which
# nested_sea_ice_simulation merges side by side with its own (keep_user_boundary_condition: the open sides stay
# NumericalEarth's, the immersed one is ours), and a check before the first step stops the run unless ClimaSeaIce sees
# NoSlip and the open sides are still there. MITgcm's (and B-SOSE i156's) default is free slip, so this departs from B-SOSE.
# Expect: ice held against the coast (the thin coastal strip fills in), a slower and less northward coastal stream, less
# coastal open water and so less coastal brine (coast_dS, 128E). Risk: ice piling in coastal corners (97E, 103E, 113-117E).
# Read: compare_ice_state (cpl_mitmelt vs cpl_noslip), compare_bsose coast rows, compare_nsidc, plot_sea_ice (largest h·ℵ).
# ONE YEAR, 2014-03-02 to 2015-03-02, against cpl_mitmelt.
#
# The run it copies:
#
# SOWinWaRP nested in B-SOSE: cpl_melt with MITgcm's spring melt. Run name cpl_mitmelt (src/run_registry.jl).
#
# _MITMELT (2026-12-11): examples/cpl_melt.jl with TWO changes, both B-SOSE's sea-ice thermodynamics (vault: Sea Ice
# Model Comparison.md), aimed at November's late retreat (cpl_melt: Nov extent +56 % over NSIDC, unchanged by the melt
# rule; Sep 15 %, Oct 33 %):
#   1. src/mitgcm_ice_ocean_heat.jl: the ocean heats the ice base at B-SOSE's McPhee rate, 3.86e-5 m/s over the WHOLE
#      cell wherever there is ice (NumericalEarth: 1.9e-5 m/s × ℵ), capped at what melts the cell's ice in 1 h. Twice the
#      basal melt at ℵ = 1, four times at ℵ = 0.5, for the same thermal driving.
#   2. src/ice_shortwave_transmission.jl: 0.30 exp(-1.5 h) of the ice's absorbed shortwave passes through bare ice
#      (snow < 1 mm) into the ocean's penetrating shortwave (NumericalEarth: none). Energy moved, not added.
# Expect: earlier, faster spring retreat (Oct-Dec extent down), a warmer-then-fresher 65-60S surface in summer. Risk:
# Feb (already -18 %) goes further under. Read: compare_nsidc Oct-Dec and Feb; compare_bsose 70-65S/65-60S; ice_growth_budget.
# ONE YEAR, 2014-03-02 to 2015-03-02, against cpl_melt.
#
# The run it copies:
#
# SOWinWaRP nested in B-SOSE: cpl_turn17_ne6e6 with Hibler's melt-area rule. Run name cpl_melt (src/run_registry.jl).
#
# _MELT (2026-12-10): examples/cpl_turn17_ne6e6.jl with ONE change, the area ClimaSeaIce removes when ice melts
# (src/clima_sea_ice_hibler_melt.jl). ClimaSeaIce 0.7.4's ProportionalEvolution takes ∂ℵ = ℵ/(2h) ∂𝓋 with h the ice's own
# thickness; Hibler (1979) and MITgcm (B-SOSE) take ℵ/(2h̄) ∂𝓋 = 1/(2h) ∂𝓋 with h̄ = hℵ the cell mean. So ours opens water
# only ℵ times as fast per unit volume melted and turns the rest into thinning (identical at ℵ = 1). WHY: cpl_turn17_ne6e6's
# Oct-Nov extent is 53-59% over NSIDC, ice lingers at 62-66S (surface ΔT -0.5 to -0.9 °C in Dec-Feb) and never reaches
# 60-55S (salty +0.03 g/kg there; memory: surface-bias-three-bands, climaseaice-melt-area-term). Both places the rule
# appears are changed: the concentration step and the inline melt/freeze branch solve of the layered (snow) kernel.
# Expect: faster area retreat once leads open (Nov-Feb), more open water taking up the spring sun; possibly thicker
# ice per ice area. It does not by itself push ice north to 60S. Read: compare_nsidc (Oct-Dec extent), compare_bsose
# (65-60S, 70-65S summer ΔT; 60-55S ΔS), ice_meridional_transport (60S), ice_growth_budget.
# ONE YEAR, 2014-03-02 to 2015-03-02, as cpl_hc05: compare with cpl_turn17_ne6e6's first year.
#
# The run it copies:
#
# SOWinWaRP nested in B-SOSE: cpl_turn17 ON THE UPGRADED PACKAGES. Run name cpl_turn17_ne6e6 (src/run_registry.jl).
#
# _NE6E6 (2026-12-07): examples/cpl_turn17.jl unchanged in its physics settings, run on NumericalEarth 6e6d5389
# (ss/nested-ocean-model, 2026-12-01, v0.9.5), Oceananigans 0.118.3 and ClimaSeaIce 0.7.4 (tools/pin_upgrade.jl, in the
# one SOWinWaRP-nested checkout) instead of NumericalEarth 768ed1d, Oceananigans 0.117.2, ClimaSeaIce 0.7.2. The control
# for the upgrade: what moves against cpl_turn17 is the upgrade. What the upgrade brings:
#   boundaries  Oceananigans #6507: radiating velocity boundaries stepped AFTER the barotropic correction (spurious flow
#               along open sides where a slope balances geostrophic flow: the ACC at the west face, -6 Sv in the 90E
#               boundary column); #6538, #6484 (partial-cell momentum). #6524 NetInflow is in Oceananigans but
#               NumericalEarth does not use it yet (#938, open): no volume constraint here either.
#   pressure    NumericalEarth 7e86edc1: the child now FEELS the ERA5 sea-level pressure (BarotropicPotentialForcing,
#               which never reached a NestedModel child at 768ed1d). a2190a0c/b2eb617d/67a07912: with
#               parent_includes_inverse_barometer = false the Flather exterior η and the initial η get the child's own
#               inverse-barometer sea level -(p - ⟨p⟩)/(ρ₀ g), every step, from the pressure it is forced with. Our
#               sample_parent! hook below still takes B-SOSE's (monthly) inverse barometer OUT of the parent η, so the
#               exterior is B-SOSE η without its IB plus the child's live IB: no double count. Keep the hook; dropping
#               it with this setting would count the IB twice.
#   ice         #967 parent ice enters ice-free boundary cells: upstream's boundary_ice_velocity is now the same as
#               ours (the faster inward of parent and interior); ours is kept, and the asserts check both agree.
#               ClimaSeaIce #222 (exterior stepping) is only in 0.7.5, so our ice-halo stepping stays.
#   mixing      #605 (automatic): CATKE gets the penetrating shortwave (convective scales count what the mixed layer
#               absorbs). Checked at start: the run stops if CATKE did not get it.
# The run also stops at start if the loaded versions are not these three. Compare against cpl_turn17: west-face
# transport (barotropic_circulation, transport_timeseries), domain-mean η drift and fronts (front_position), 55-60S
# EKE (compare_eke), ice (compare_nsidc, ice_meridional_transport), and compare_bsose / zonal_bias.
#
# The previous run, kept for reference:
#
# SOWinWaRP nested in B-SOSE: cpl (the _ibobc_iceload run) with B-SOSE i156's 17° ICE-OCEAN TURNING ANGLE. Run name cpl_turn17
# (family cpl + one change; src/run_registry.jl).
#
# _TURN17 (2026-12-03): MITgcm turns the ice-ocean drag by SEAICE_waterTurnAngle (17° in i156's data.seaice);
# ClimaSeaIce's SemiImplicitStress has no turning. MITgcm master pkg/seaice/seaice_lsr.F (checked 2026-12-03), with
# D = ρ₀ Cᴰ |u_w - u_i| and Δ = water - ice:
#     FORCEX += D (cos θ Δu - sign(f) sin θ Δv)
#     FORCEY += D (cos θ Δv + sign(f) sin θ Δu)
# and the ocean gets the equal and opposite stress. This run does the same on both sides; nothing else changes:
#   ice:   TurnedIceOceanStress wraps the stock SemiImplicitStress (same Cᴰ, ρ₀, surface velocities). The cos θ part
#          stays implicit (coefficient D cos θ); the sin θ cross term is explicit, re-evaluated every EVP substep.
#   ocean: NumericalEarth gives the ocean -λ uⁱ + λ uᵒ with λ from the same implicit coefficient (so D cos θ here);
#          a method of compute_sea_ice_ocean_fluxes! on this coupled model's type adds the same cross term to the
#          explicit part right after the stock kernel, before the net ocean fluxes are assembled.
#   sign(f) = -1: the whole domain is south of the equator (checked at start).
#   Marginal ice (below 1 kg/m² or ℵ 1e-3) keeps the stock untwisted free drift.
# Why: our winter ice crosses 65S at 12x B-SOSE's volume (Jun-Oct 1700 vs 139 km³) and melts at 65-60S. At 65S
# (tools/ice_drift_drivers.jl, Jun-Oct) ice v is 2.9 vs 0.4 cm/s while ice u (-14.7 vs -16.1), the top-cell ocean v
# (-1.9 vs -1.7) and the wind agree; the water moves ~+10 cm/s east relative to the ice, so the turned drag pushes
# the ice south by the equivalent of sin 17° x 10 ≈ 3 cm/s of relative v: the size of the gap.
# Watch: the daily "ice-ocean turning" log (the hook's call count, and mean ice v at 65S, which should fall toward
# B-SOSE's ~0-1 cm/s in winter). Judge with tools/ice_meridional_transport.jl and tools/compare_meop.jl ONLY=surface.
#
# The previous run, kept for reference:
#
# SOWinWaRP (90-150E, 70-45S, 1/6°) nested in B-SOSE, with B-SOSE's closure: CATKE (for GGL90) under its constant backgrounds,
#
# _ICELOAD (2026-11-27): this is the _ibobc run with B-SOSE's sea-ice load added back to the parent η the nest samples
# (+(910 SIheff + 330 SIhsnow)/1027, after the inverse barometer; see "Parent η without B-SOSE's sea-ice load" below and
# examples/sowinwarp_nested_bsose_ggl_bsoseflux_iceload.jl). B-SOSE's ETAN carries the load, the child (ClimaSeaIce
# does not load the ocean) does not, and Flather turned the difference into the runs' wrong boundary transports: the
# coastal band left through 150E eastward where B-SOSE brings ~7 Sv west in. Fixed in the _bsoseflux test (Mar-May 2014).
# Run name bsose_ggl_hj_pr207_icein_mitbulk_mar_iceobc2_ibobc_iceload.
# and sea ice that enters the open sides at B-SOSE's drift speed (see "Sea ice" below).
#
# THE _iceobc2 RUN WITH B-SOSE's INVERSE-BAROMETER PART TAKEN OUT OF THE η IT TAKES FROM THE PARENT (see "Parent η
# without the inverse barometer"). One change; same dates, other physics and outputs. Run name
# bsose_ggl_hj_pr207_icein_mitbulk_mar_iceobc2_ibobc.
#
# B-SOSE i156 was forced with atmospheric loading, so its ETAN holds the static response -(p - p̄)/(ρ₀ g); the nest gets
# no atmospheric pressure (NumericalEarth 768ed1d: forcing_barotropic_potential has no NestedModel method).
# tools/ib_check.jl on _iceobc2: its 47-55S drop in η is B-SOSE's at day 0 and 15-18% larger from day 1 on, by +0.161 m
# on average where (p(47S) - p(55S))/(ρ₀ g) is +0.163 m; per cell B-SOSE's ETAN follows -(p - p̄)/(ρ₀ g) with median
# slope 0.67, the run's η 0.07. The child drops that part in its interior within a day, but its Flather exterior (the
# only way the parent's η reaches it) and its initial η still carry it: a 0.1-0.2 m pressure-shaped η at the open
# faces that nothing in the child holds up. Here the parent η the child samples, boundaries and initial state alike,
# gets + (p - p̄)/(ρ₀ g) back, from ERA5 msl monthly means interpolated in time as B-SOSE's monthly ETAN is, p̄ the
# month's mean over the nest's wet columns (so the box-mean η the faces see is unchanged; only the IB slopes go).
# The alternative, forwarding the pressure to the child (upstream 7e86edc1 with the IB Flather option a2190a0c), is
# newer than our pin.
#
# The previous run, kept for reference:
#
# SOWinWaRP (90-150E, 70-45S, 1/6°) nested in B-SOSE, with B-SOSE's closure: CATKE (for GGL90) under its constant backgrounds,
# and sea ice that enters the open sides at B-SOSE's drift speed (see "Sea ice" below).
#
# THE _icein_mitbulk_mar_iceobc RUN WITH THE SEA-ICE HALO ACTUALLY FILLED (see "Sea-ice open boundaries, stepped").
# One change: a two-method fix to Oceananigans' land test for the ice's open boundaries. Same dates, physics and outputs.
#
# Why: _iceobc's daily "ice OBC day" log shows the ice halo at exactly 0 on both sides for all 720 days, so no ice ever
# entered (east inflow 0-23 km³/month against B-SOSE's 26-180; net -1963 km³ through the sides against -700). The step
# ran, and wrote zero. TracerReservoir's step_exterior_state! (Oceananigans 0.117.2, tracer_reservoir.jl) sets the halo
# to zero where immersed_boundary_point says the first interior cell is land, and that test (open_boundary_utils.jl)
# takes the field's own k. The ice fields are surface fields (z location Nothing) on the ocean's immersed grid, so k = 1:
# the BOTTOM level, which is land almost everywhere. Reproduced on a small immersed grid (scratch icehalo.jl): halo 0.434
# after four 6 h inflow steps on a plain grid, 0.0 with the floor above the bottom level, 0.434 again with this fix, and
# still 0 where the column is land at the surface.
#
# It also corrects the _iceobc header below: the exterior was never "what set_parent_sea_ice! copied at t = 0". The halo
# fill leaves an open boundary's exterior alone, so set! never filled it, and it was zero (its allocation) in every
# nested run so far. No nested run has had sea ice coming in through its sides.
#
# The previous run, kept for reference:
# THE _icein_mitbulk_mar RUN WITH THE SEA-ICE OPEN BOUNDARIES STEPPED IN TIME (see "Sea-ice open boundaries, stepped"
# below), and η written as it is (see "Output"). Nothing else changed: same dates, physics and output files.
#
# Why: ice_side_transport on _mitbulk_mar took ~22 km³ of ice in through the WEST side over two years against B-SOSE's
# ~616, where the June-start _icevel run took ~150: the ice outside the boundary stayed what it was at start_date (almost
# none at 90E in March). The cause is in the code, not the physics: the h, ℵ and snow boundary conditions are
# ValueBoundaryCondition with the TracerReservoir scheme, whose exterior (halo) state only the time stepper moves
# (cache_boundary_conditions! then step_boundary_conditions!; Oceananigans 0.117.2 open_boundary_utils.jl: "the halo fill
# leaves it in place"). Oceananigans' ocean stepper calls them; ClimaSeaIce 0.7.2's time_step! does not (ClimaSeaIce #222),
# so the exterior stayed what set_parent_sea_ice! copied at t = 0, all run, in every nested run so far.
#
# The previous run, kept for reference:
# THE _icein_mitbulk_z RUN STARTED IN SUMMER: 2014-03-02T06 to 2016-03-01T06 instead of 2014-06-01 to 2016-06-01, nothing
# else changed. Why: a June start copies B-SOSE's growing winter ice (MITgcm's, no snow) into ClimaSeaIce, which then
# carries that mismatch through its first winter; at the March minimum there is little ice to copy and the first winter
# is ClimaSeaIce's own. Against _icein_mitbulk it shows what the start season does to the coastal ice pile (97E, 103E,
# 113-117E), the side ice transport (tools/ice_side_transport.jl; a boundary ice state frozen at start_date would show
# as a different inflow) and the first-year drift. Spira profiles have B-SOSE's summer MLD ~25% too shallow at 65-45S
# and _icein_mitbulk's right (tools/compare_spira_mld.jl), so starting from B-SOSE's summer mixed layer is expected to
# deepen it within days.
#
# From _icein_mitbulk_z, the June-start version, it keeps the two extra output files: u, v, T and S daily at 105 m and 200 m
# (_z105.nc, _z200.nc; see "Output"), for comparing the run's interior variability with B-SOSE's (5-day records
# at the same levels). 100 m is a level face on B-SOSE's grid, so the level written is the 100-110 m cell; 200 m
# is the 190-210 m cell's centre. Each file is ~630 MB for the two years (one level of the 360 x 150 grid,
# Float32, daily), the size of _surface.nc. A separate run name so _icein_mitbulk's files are not overwritten.
#
# _icein_mitbulk was the _icein_k1e5 run (κz = 1e-5) with one change: the air-sea turbulent fluxes over open water follow Large & Yeager
# (2004), as MITgcm's EXF bulk formulae in B-SOSE do, instead of NumericalEarth's default similarity theory with a
# constant Charnock parameter of 0.02. That default gives a neutral drag coefficient 20-26% above Large & Yeager at
# 7-15 m/s (u★³, the wind's mixing energy, +35-40%), and B-SOSE's open-water stress (oceTAUX/Y) is Large & Yeager to
# within 5%. Why: compare_mld_5day on _k1e5 has the open-water mixed layer right in winter north of 55S but 1.4-2x
# too deep in summer and spring in every band, and tools/single_column_bsose.jl driven by B-SOSE's OWN stress and heat
# flux (Nov 2014-Mar 2015, 60S, 57S, 52S at 120E) gets B-SOSE's summer mixed layer with CATKE to within 5-10 m. So the
# summer excess comes from the run's own surface fluxes, not the closure. Large & Yeager here sets the heat and
# moisture transfer too (its Stanton and Dalton numbers), as in EXF.
# NOT changed: the air-ice fluxes (still similarity theory over ice), relative wind, and the single 10 m reference
# height that ERA5's 2 m temperature and humidity are also read at (Large & Yeager here inherits it).
#
#     julia --project=. examples/sowinwarp_nested_bsose_ggl_icein_mitbulk_mar_iceobc.jl
#
# A fixed configuration: every setting is written below, nothing is read from the environment. Two years from
# 2014-03-02T06:00 as bsose_ggl_hj_pr207_icein_mitbulk_mar_iceobc, on B-SOSE's own bathymetry and levels, with Hammond & Jones
# (2016) Antarctic fresh water. Otherwise as examples/sowinwarp_nested.jl (fix9): open-boundary sea ice from
# B-SOSE, ERA5, penetrating shortwave, no ice grounding. Writes the same NetCDF files, so every tool in tools/
# reads it: <RUN_NAME>_{surface,midlon,free_surface,surface_fluxes,eke,sea_ice}.nc, plus _z105.nc and _z200.nc.

# HDF5 file locking off, before any library opens a file: Oceananigans' NetCDFWriter reopens its files at every
# write, and with locking on, anyone reading them meanwhile (a tool on the login node) makes that reopen fail and
# kills the run. 2Y_nested_bsose_conv_hj stopped that way when tools/locate_ice_pile.jl read it (2026-11-16).
ENV["HDF5_USE_FILE_LOCKING"] = "FALSE"

using CUDA                          # defines GPU()
using CopernicusClimateDataStore    # an ERA5 backend: the ERA5 constructors call `download` even when the files exist
using NumericalEarth
using NumericalEarth.DataWrangling: metadata_path, bracketing_dates
using NumericalEarth.EarthSystemModels.InterfaceComputations: LargeYeagerTransferCoefficients   # not exported at top level
using NumericalEarth.SeaIces.ClimaSeaIce: IncrementalRemapping
using Oceananigans
using Oceananigans.Units
using Oceananigans.Diagnostics: NaNChecker
using Oceananigans.ImmersedBoundaries: immersed_inactive_node
using Oceananigans.BoundaryConditions: fill_halo_regions!, cache_boundary_conditions!, step_boundary_conditions!
using Oceananigans.OutputReaders: Clamp
using Oceananigans.TurbulenceClosures: HorizontalScalarDiffusivity, VerticalScalarDiffusivity
using Oceananigans.TurbulenceClosures.TKEBasedVerticalDiffusivities: CATKEVerticalDiffusivity, CATKEMixingLength, CATKEEquation
using Oceananigans.TimeSteppers: VerticallyImplicitTimeDiscretization
using NCDatasets                    # loads Oceananigans' NetCDFWriter
using Dates, Printf

include(joinpath(@__DIR__, "..", "src", "setup_bsose.jl"))          # BSOSEMonthly, resolve_bsose_filename, load_coord
include(joinpath(@__DIR__, "..", "src", "coastal_freshwater.jl"))   # coastal_freshwater_forcing

# ## Run settings

const SMOKE    = false      # true: 2 days, 6-hourly output
# The same run as examples/sowinwarp_nested_bsose_ggl.jl (2Y_nested_bsose_ggl_hj_pr207_icevel) except for the inflow speed of
# the sea ice at the open sides (boundary_ice_velocity below).
# They are separate files so that no setting changes between submissions: a job reads its script when it starts.
const RUN_NAME = SMOKE ? "cpl_bsgrid_smoke" : "cpl_bsgrid"   # short names: src/run_registry.jl
const RUN_DIAGNOSTICS = true                   # after the run, queue the diagnostics and the movies as CPU jobs (src/submit_diagnostics.jl)
const DIAG_CONTROL    = "cpl_mitlead"          # the run the diagnostics compare against (this arm's base)

# The packages this run is for (tools/pin_upgrade.jl). Stop now, not two years from now, if the checkout has others.
let want = (NumericalEarth = v"0.9.5", Oceananigans = v"0.118.3", ClimaSeaIce = v"0.7.4"),
    have = (NumericalEarth = pkgversion(NumericalEarth), Oceananigans = pkgversion(Oceananigans), ClimaSeaIce = pkgversion(NumericalEarth.SeaIces.ClimaSeaIce))
    have == want || error("this run needs $want, the checkout loads $have: run tools/pin_upgrade.jl")
    @info "packages: NumericalEarth $(have.NumericalEarth) (6e6d5389), Oceananigans $(have.Oceananigans), ClimaSeaIce $(have.ClimaSeaIce)"
end
const BDIR     = "/storage/scratch1/1/vnguyen480/SOWinWaRP/data"   # B-SOSE, its grid.nc, the 5-day ice (ERA5: so_data_path)
const ARCH     = GPU()

start_date = DateTime(2014, 3, 2, 6)       # a native B-SOSE stamp: the nest looks the initial state up by exact date.
                                           # i156's monthly stamps drift ~10 h a month: February 2014's mean is
                                           # stamped 2014-03-02T06:00 (June's happens to be 2014-06-01T12:00).
end_date   = SMOKE ? DateTime(2014, 3, 4, 6) : DateTime(2015, 3, 2, 6)    # _MELT: ONE year, 365 days (header)
const Δt_max = 30minutes     # the longest step the wizard may take; sets the barotropic substeps. See "Ocean"
const CFL    = 0.8          # the wizard's horizontal Courant number, ocean and ice
output_interval = SMOKE ? 6hours : 1days

for name in ("RUN_NAME", "END_DATE", "SMOKE", "PICKUP", "ARCH", "BSOSE_DIR", "ERA5_DIR")
    haskey(ENV, name) && @warn "$name = $(ENV[name]) is set in the environment; this script ignores it"
end
ARCH isa GPU && !CUDA.functional() && error("CUDA is not functional on this node. Check the GPU allocation.")
@info "$RUN_NAME: $start_date to $end_date"
include(joinpath(@__DIR__, "..", "src", "run_name_guard.jl"))
guard_run_name(RUN_NAME)   # stop if another job is writing this run's files
include(joinpath(@__DIR__, "..", "src", "run_registry.jl"))
const RUN_OUTPUT = mkpath(run_dir(RUN_NAME))   # output/<RUN_NAME>/: every NetCDF file this run writes

# ## Grid
#
# _BSGRID: B-SOSE i156's own grid over 90-150°E, ~70-45°S: 1/6° in longitude, i156's Mercator latitudes (header),
# on its 52 static levels (4.2 m at the surface to 400 m, 6000 m), so the parent lands on the child cell for cell and
# level for level, and the top cell is the layer B-SOSE's surface fields describe.

include(joinpath(@__DIR__, "..", "src", "bsose_native_grid.jl"))   # bsose_native_latitudes
const BSG = bsose_native_latitudes(BDIR; south = -70.0, north = -45.0)
const λ₁, λ₂ = 90.0, 150.0
const φ₁, φ₂ = BSG.faces[1], BSG.faces[end]       # the B-SOSE faces nearest 70S and 45S
const φC = BSG.centres                              # B-SOSE's YC on the nest's rows
const SCALING = 6                                   # LONGITUDE only: 1/6°
const Nx, Ny = Int(SCALING * (λ₂ - λ₁)), length(φC)  # 360 x ~293
@info @sprintf("grid (_BSGRID): B-SOSE i156 rows %d-%d, faces %.4f to %.4f, Δφ %.4f to %.4f°, %d x %d x 52",
               first(BSG.rows), last(BSG.rows), φ₁, φ₂, extrema(diff(BSG.faces))..., Nx, Ny)

const BSOSE_DRF = [4.2, 5.0, 5.9, 6.9, 8.5, 9.5, 10.0, 10.0, 10.0, 10.0,
                   10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 13.0, 17.0, 20.0, 20.0,
                   20.0, 20.0, 20.0, 20.0, 22.0, 30.0, 38.0, 45.0, 50.0, 50.0,
                   53.0, 72.0, 100.0, 100.0, 100.0, 100.0, 100.0, 150.0, 200.0, 200.0,
                   200.0, 220.0, 300.0, 380.0, 400.0, 400.0, 400.0, 400.0, 400.0, 400.0,
                   400.0, 400.0]
z = reverse(-vcat(0.0, cumsum(BSOSE_DRF))) .+ 0.0     # faces bottom to top; .+ 0.0 turns -0.0 into 0.0
const Nz = length(z) - 1

underlying_grid = LatitudeLongitudeGrid(ARCH; size = (Nx, Ny, Nz), halo = (7, 7, 7), z,
                                        longitude = (λ₁, λ₂), latitude = BSG.faces)
let φg = Array(Oceananigans.Grids.φnodes(Oceananigans.Architectures.on_architecture(CPU(), underlying_grid), Center()))[1:Ny]
    maximum(abs.(φg .- φC)) < 1e-4 || error("the grid's centres are up to $(maximum(abs.(φg .- φC)))° off B-SOSE's YC")
end

# ## Bathymetry: B-SOSE's own
#
# `Depth` in B-SOSE's grid.nc (partial cells included). _BSGRID: the nest's cells ARE B-SOSE's, so each nest cell takes
# its one B-SOSE cell's depth, at least 10 m deep where wet. Only the ocean connected to the open sides is kept.
# (XG/YG in that grid.nc are corrupt and RAC is missing over land, so neither is read.)

function bsose_bottom_height(path)
    ds = NCDataset(path)
    X = Float64.(ds["XC"][:, 1])
    Y = Float64.(ds["YC"][1, :])
    D = Float64.(coalesce.(ds["Depth"][:, :], 0.0))
    close(ds)

    columns = findall(x -> λ₁ < x < λ₂, X)
    length(columns) == Nx || error("$path has $(length(columns)) longitudes in $(λ₁)-$(λ₂)E, the nest $Nx")
    maximum(abs.(X[columns] .- (λ₁ .+ ((1:Nx) .- 0.5) ./ SCALING))) < 1e-4 || error("$path's columns are not the nest's")
    maximum(abs.(Y[BSG.rows] .- φC)) < 1e-4 || error("$path's YC rows $(BSG.rows) are not the nest's rows")
    Dn = D[columns, BSG.rows]
    zb = [Dn[i, j] > 0 ? -max(Dn[i, j], 10.0) : 0.0 for i in 1:Nx, j in 1:Ny]

    # one basin: the ocean reachable from the open sides (W, E, N)
    reached = falses(Nx, Ny)
    queue = [(i, j) for i in 1:Nx, j in 1:Ny if (i == 1 || i == Nx || j == Ny) && zb[i, j] < 0]
    foreach(c -> reached[c...] = true, queue)
    while !isempty(queue)
        i, j = pop!(queue)
        for (a, b) in ((i-1, j), (i+1, j), (i, j-1), (i, j+1))
            (1 <= a <= Nx && 1 <= b <= Ny && !reached[a, b] && zb[a, b] < 0) || continue
            reached[a, b] = true
            push!(queue, (a, b))
        end
    end
    zb[.!reached] .= 0.0
    return zb
end

# Dead-end pockets (ocean with land on 3 or 4 sides) become land, repeatedly, so one-cell inlets close from
# their dead end outward. 2Y_nested_seaice_fix1's 10 m inlet under a polynya went from 34.5 to 46 g/kg in 26 days.
function fill_dead_end_pockets!(zb)
    land(i, j) = 1 <= i <= Nx && 1 <= j <= Ny && zb[i, j] >= 0   # off the grid counts as ocean
    filled = 0
    while true
        pockets = [(i, j) for i in 1:Nx, j in 1:Ny
                   if zb[i, j] < 0 && count((land(i-1, j), land(i+1, j), land(i, j-1), land(i, j+1))) >= 3]
        isempty(pockets) && return filled
        foreach(c -> zb[c...] = 0, pockets)
        filled += length(pockets)
    end
end

zb = bsose_bottom_height(joinpath(BDIR, "grid.nc"))
filled = fill_dead_end_pockets!(zb)
bottom_height = Field{Center, Center, Nothing}(underlying_grid)
set!(bottom_height, reshape(zb, Nx, Ny, 1))
fill_halo_regions!(bottom_height)
@info "bathymetry: B-SOSE i156 Depth, $(count(zb .< 0)) wet columns, $filled dead-end pocket cells filled"

grid = ImmersedBoundaryGrid(underlying_grid, PartialCellBottom(bottom_height; minimum_fractional_cell_height = 0.2);
                            active_cells_map = true)

# ## Ocean, nested in B-SOSE
#
# BAROTROPIC SUBSTEPS, fixed once, as PanArcticShenanigans' panarctic.jl does: the split-explicit free surface is
# given `fixed_Δt = Δt_max`, so its substep count N is the one Δt_max needs. Each substep is 2Δt/N, shorter when Δt
# is, so any Δt up to Δt_max is stable and the wizard can still vary Δt below it. NumericalEarth's default sets
# only `cfl`, and then the count changed with every new Δt; each new count compiles a new unrolled substep loop,
# the likely cause of our runs' slow first ~10 days (3-12 s a step, then ~0.1 s).
# Advection is NumericalEarth's default, as panarctic.jl's: WENO, vertically implicit where the vertical Courant
# number passes 0.5 (AdaptiveVerticallyImplicitDiscretization), so only the horizontal Courant number limits Δt.
#
# nested_ocean_simulation reads B-SOSE monthly T, S, u and v on strips along the open sides (W, E, N; the south
# is Antarctica) and starts the ocean from B-SOSE on start_date. Every parent record is held in memory, loaded
# before the first step. NumericalEarth's defaults for the open boundaries, the Flather barotropic exterior, the
# bathymetry blend toward B-SOSE's seafloor and the 1/6-hour relaxation band.
#
# CLOSURE: B-SOSE's, as Verdy & Mazloff (2017) describe it: the GGL90 mixed-layer scheme (Gaspar et al. 1990, a
# one-equation TKE closure) over Table 1's constant backgrounds, ν, κ = 10 m²/s horizontal and νz = 1e-3, κz = 1e-4
# m²/s vertical; no eddy parameterization. Oceananigans has no GGL90, so CATKE, the same kind of scheme, stands in,
# built exactly as NumericalEarth's default_ocean_closure (Cᵇ = 0.01, Cᵂϵ = 1.0): against the CATKE control, only the
# two constant terms differ. (Those constants are the 1/3° B-SOSE's; i156 is 1/6° and may use others.) The vertical
# background is implicit. κz = 1e-4 m²/s is ~10x the observed interior diffusivity: B-SOSE's adjoint corrects for
# it, a free-running nest does not. 2Y_nested_bsose_ggl_hj mixed 10-90 m too deep at 65-45S; the control says whether
# these constants are why.
# HERE κz = 1e-5: i156's own value below the mixed layer (see the header), so this is B-SOSE's background, not Table 1's.
# The constants alone, without the TKE scheme (2Y_nested_bsose_conv_hj), left the wind's momentum in the 4.2 m top
# cell (Ekman depth √(2νz/f) ≈ 4 m) and spun the surface up to 2-4.6 m/s.
#
# COASTAL FRESHWATER: Hammond & Jones (2016), the Antarctic ice-shelf melt, iceberg melt and runoff B-SOSE
# prescribes (341 Gt/yr in the box, at most 2.7 m/yr), constant in time, as a virtual salt flux in the top cell
# added to the nest's relaxation. tools/hammond_jones_freshwater.jl writes coastal_freshwater_hj.nc; what falls on
# our land is spread over the wet cells within 6 cells. Not the B-SOSE residual of fix5-fix9, whose polynya
# hotspots (20-44 m/yr) follow the winter ice term, not melt.

dataset = BSOSEMonthly(dir = BDIR, iteration = 156)
parent_records = length(bracketing_dates(dataset, :temperature, (start_date, end_date)))

closure = (CATKEVerticalDiffusivity(VerticallyImplicitTimeDiscretization(), Float64;
                                    mixing_length = CATKEMixingLength(Cᵇ = 0.01),
                                    turbulent_kinetic_energy_equation = CATKEEquation(Cᵂϵ = 1.0)),
           HorizontalScalarDiffusivity(ν = 10.0, κ = 10.0),
           VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(); ν = 1e-3, κ = 1e-5))
@info "closure: ggl -- CATKE (NumericalEarth's default) plus Laplacian 10 m²/s horizontal and νz, κz = 1e-3, 1e-5 m²/s (κz from B-SOSE i156, not Table 1)"

coastal_freshwater = coastal_freshwater_forcing("coastal_freshwater_hj_bsgrid.nc", bottom_height;   # _BSGRID: GRID=bsose
                                                λ₁, φ₁, scaling = SCALING, arch = ARCH, φ_faces = BSG.faces)

# ## Parent η without the inverse barometer (see the header)
#
# NumericalEarth's nest samples the parent's η in one place, sample_parent!(field, (Center(), Center(), nothing),
# source, time) (NestedModels/ocean_boundary_bands.jl at 768ed1d): the one-cell η band of every open side
# (OceanBoundaryExchanger, the Flather exterior) and the initial η (set_from_parent!). No other field has that location
# (the sea ice's boundaries do not call it), so a method for that location adds X = (p - p̄)/(ρ₀ g) after the
# package's sampling, at every point of the field, halos included.
import NumericalEarth.NestedModels: sample_parent!
using Oceananigans.Architectures: architecture, on_architecture

const IB_ρ₀g  = 1027.0 * 9.81      # Pa per metre of sea water: 1 hPa ≈ 0.99 cm
const IB_HALO = 7                  # the grid's halo, so X covers every index a band field can hold

# Monthly mean X on the nest's cell centres (halos included), at mid-month, for the months bracketing the run
function inverse_barometer_months(first_date, last_date, era5_dir, wet)
    files = filter(f -> startswith(f, "mean_sea_level_pressure_") && endswith(f, ".nc"), readdir(era5_dir))
    λc = [λ₁ + (i - 0.5) / SCALING for i in 1-IB_HALO:Nx+IB_HALO]
    φc = BSG.halo_centres(IB_HALO)                        # _BSGRID: B-SOSE's rows, halos included
    times, Xs = Float64[], Matrix{Float64}[]
    m = DateTime(year(first_date), month(first_date)) - Month(1)
    while m <= DateTime(year(last_date), month(last_date)) + Month(1)
        fy = filter(f -> startswith(f, "mean_sea_level_pressure_$(year(m))_"), files)
        isempty(fy) && error("no ERA5 mean_sea_level_pressure_$(year(m))_*.nc in $era5_dir for the inverse barometer")
        P = NCDataset(joinpath(era5_dir, first(fy))) do e
            lon, lat = mod.(Float64.(e["longitude"][:]), 360), Float64.(e["latitude"][:])
            t = e["valid_time"][:]
            sel = findall(d -> year(d) == year(m) && month(d) == month(m), t)
            isempty(sel) && error("$(first(fy)) has no hours in $(Dates.format(m, "yyyy-mm"))")
            Pm = dropdims(sum(Float64.(e["msl"].var[:, :, first(sel):last(sel)]); dims = 3); dims = 3) ./ length(sel)
            Pm[[argmin(abs.(lon .- mod(x, 360))) for x in λc], [argmin(abs.(lat .- y)) for y in φc]]
        end
        interior = P[IB_HALO+1:IB_HALO+Nx, IB_HALO+1:IB_HALO+Ny]
        p̄ = sum(interior[wet]) / count(wet)
        push!(Xs, (P .- p̄) ./ IB_ρ₀g)
        push!(times, Dates.value(m + Millisecond(round(Int, Dates.value(Day(daysinmonth(m))) * 43_200_000)) - first_date) / 1000)
        m += Month(1)
    end
    return times, Xs
end

const IB_TIMES, IB_X = inverse_barometer_months(start_date, end_date, so_data_path("era5"), zb .< 0)

function add_inverse_barometer!(field, time)
    n = clamp(searchsortedlast(IB_TIMES, time), 1, length(IB_TIMES) - 1)
    w = clamp((time - IB_TIMES[n]) / (IB_TIMES[n+1] - IB_TIMES[n]), 0.0, 1.0)
    is, js = axes(field.data, 1) .+ IB_HALO, axes(field.data, 2) .+ IB_HALO
    X = (1 - w) .* IB_X[n][is, js] .+ w .* IB_X[n+1][is, js]
    d = parent(field.data)
    d .+= on_architecture(architecture(field), reshape(X, size(d)))
    return nothing
end

# ## Parent η without B-SOSE's sea-ice load (the ICE-LOAD ARM)
#
# B-SOSE ETAN = η - (ρᵢ hᵢ + ρₛ hₛ)/ρ₀ under ice; the child has no load, so the parent η it sees gets the load added
# back. Monthly SIheff (and SIhsnow if its monthly file is in BDIR; without it the load is ~12% low), each month at
# its centre, linear in time between months, on the nest's cells and halo by nearest B-SOSE cell (the nest shares
# B-SOSE's 1/6° grid). Land and missing values are 0.

const ρᵢ_LOAD, ρₛ_LOAD, ρ₀_LOAD = 910.0, 330.0, 1027.0

"The monthly file of `token` in BDIR (any case), or nothing."
function monthly_file(token)
    want = lowercase("$(token)_bsoseI156_2013to2024_monthly.nc")
    hits = filter(f -> lowercase(f) == want, readdir(BDIR))
    return isempty(hits) ? nothing : joinpath(BDIR, first(hits))
end

function ice_load_months(first_date, last_date)
    fi = monthly_file("SIheff"); fi === nothing && error("no SIheff monthly file in $BDIR for the ice load")
    fs = monthly_file("SIhsnow")
    fs === nothing ? @warn("no SIhsnow monthly file in $BDIR: the ice load is ice only (~12% low)") :
                     @info("ice load: $(basename(fi)) + $(basename(fs))")
    xc, yc = NCDataset(joinpath(BDIR, resolve_bsose_filename(BDIR, :surface_heat_flux, 156))) do d
        load_coord(d, "XC", 1), load_coord(d, "YC", 2)
    end
    λc = [λ₁ + (i - 0.5) / SCALING for i in 1-IB_HALO:Nx+IB_HALO]
    φc = BSG.halo_centres(IB_HALO)                        # _BSGRID: B-SOSE's rows, halos included
    ii, jj = [argmin(abs.(xc .- x)) for x in λc], [argmin(abs.(yc .- y)) for y in φc]
    maximum(abs.(xc[ii[IB_HALO+1:IB_HALO+Nx]] .- λc[IB_HALO+1:IB_HALO+Nx])) < 0.01 ||
        error("the nest's columns are not B-SOSE's: the ice load would be shifted")
    jj[IB_HALO+1:IB_HALO+Ny] == collect(BSG.rows) || error("the nest's rows are not B-SOSE's: the ice load would be shifted")
    # monthly stamps sit at the month's end: the month is the stamp minus 14 days
    month_keys(f) = NCDataset(d -> [(year(t - Day(14)), month(t - Day(14))) for t in DateTime.(d["time"][:])], f)
    datavar(d, token) = something(findfirst(k -> lowercase(k) == lowercase(token), collect(keys(d))) |>
                                  (q -> q === nothing ? nothing : collect(keys(d))[q]),
                                  first(k for k in keys(d) if ndims(d[k]) == 3))
    record(f, token, n) = NCDataset(d -> Float64.(coalesce.(d[datavar(d, token)][:, :, n], 0.0)), f)
    I = (; keys_ = month_keys(fi)); S = fs === nothing ? nothing : (; keys_ = month_keys(fs))
    times, Xs = Float64[], Matrix{Float64}[]
    m = DateTime(year(first_date), month(first_date)) - Month(1)
    while m <= DateTime(year(last_date), month(last_date)) + Month(1)
        k = (year(m), month(m))
        n = findfirst(==(k), I.keys_); n === nothing && error("SIheff has no record for $k")
        load = ρᵢ_LOAD .* record(fi, "SIheff", n)[ii, jj]
        if S !== nothing
            ns = findfirst(==(k), S.keys_); ns === nothing && error("SIhsnow has no record for $k")
            load .+= ρₛ_LOAD .* record(fs, "SIhsnow", ns)[ii, jj]
        end
        load[.!isfinite.(load)] .= 0
        push!(Xs, load ./ ρ₀_LOAD)
        push!(times, Dates.value(m + Millisecond(round(Int, Dates.value(Day(daysinmonth(m))) * 43_200_000)) - first_date) / 1000)
        m += Month(1)
    end
    interior = Xs[2][IB_HALO+1:IB_HALO+Nx, IB_HALO+1:IB_HALO+Ny]
    @info @sprintf("ice load: %d months; first month max %.2f m, mean over the wet cells %.3f m", length(Xs),
                   maximum(interior), sum(interior[zb .< 0]) / count(zb .< 0))
    return times, Xs
end

const ICE_TIMES, ICE_X = ice_load_months(start_date, end_date)

function add_ice_load!(field, time)
    n = clamp(searchsortedlast(ICE_TIMES, time), 1, length(ICE_TIMES) - 1)
    w = clamp((time - ICE_TIMES[n]) / (ICE_TIMES[n+1] - ICE_TIMES[n]), 0.0, 1.0)
    is, js = axes(field.data, 1) .+ IB_HALO, axes(field.data, 2) .+ IB_HALO
    X = (1 - w) .* ICE_X[n][is, js] .+ w .* ICE_X[n+1][is, js]
    d = parent(field.data)
    d .+= on_architecture(architecture(field), reshape(X, size(d)))
    return nothing
end

function sample_parent!(field, loc::Tuple{Center, Center, Nothing}, source, time)
    invoke(sample_parent!, Tuple{Any, Any, Any, Any}, field, loc, source, time)
    add_inverse_barometer!(field, time)
    add_ice_load!(field, time)
    return field
end

@assert which(sample_parent!, Tuple{Any, Tuple{Center, Center, Nothing}, Any, Any}).module == @__MODULE__
@assert which(sample_parent!, Tuple{Any, Tuple{Face, Center, Center}, Any, Any}).module != @__MODULE__
let jn = argmin(abs.(φC .+ 47.0)) + IB_HALO, js = argmin(abs.(φC .+ 55.0)) + IB_HALO,
    ii = IB_HALO+1:IB_HALO+Nx
    drop = [sum(X[ii, jn]) / Nx - sum(X[ii, js]) / Nx for X in IB_X]
    @info @sprintf("inverse barometer: %d ERA5 months; (p - p̄)/(ρ₀ g) 47S minus 55S %.3f to %.3f m (added to B-SOSE's η where the nest samples it)",
                   length(IB_X), minimum(drop), maximum(drop))
end

ocean = nested_ocean_simulation(grid, dataset;
                                dates = (start_date, end_date),
                                dir = BDIR,
                                parent_time_indices_in_memory = parent_records,
                                # B-SOSE's η reaches the nest WITHOUT its inverse barometer (our sample_parent! hook):
                                # upstream adds the child's own back at the faces and at start. See the header.
                                parent_includes_inverse_barometer = false,
                                # _BSGRID: cpl_mitlead's band widths in cells; the defaults count cells of the
                                # finest spacing (0.057° at 70S), which would make them 12 and 6 (header)
                                relaxation_width = 4,
                                bathymetry_blend_width = 2,
                                forcing = coastal_freshwater,
                                closure,
                                Δt = 1minutes,
                                free_surface = SplitExplicitFreeSurface(grid; cfl = 0.7, fixed_Δt = Δt_max))

child = ocean.model.child   # the regional ocean; ocean.model also holds the B-SOSE parent

# The upgrade's two automatic physics changes: stop if either did not take.
# NumericalEarth #605: CATKE holds the penetrating shortwave (Oceananigans' model constructor, with_penetrative_radiation)
let pr = child.closure[1].penetrative_radiation
    pr === nothing && error("CATKE got no penetrative radiation: not the upgraded packages (#605), or the wiring changed")
    @info "CATKE penetrative radiation: $(nameof(typeof(pr))) (NumericalEarth #605)"
end
# 7e86edc1: the child carries the atmosphere's pressure potential (filled by the coupler from ERA5 msl)
isnothing(NumericalEarth.Oceans.forcing_barotropic_potential(ocean.model)) &&
    error("the nested ocean has no atmospheric pressure potential: the child would feel no pressure (7e86edc1)")
@info "atmospheric pressure: the child is forced by the ERA5 sea-level pressure; the Flather exterior adds its inverse barometer"

# Penetrating shortwave. The coupler finds the ocean's TwoColorRadiation with get_radiative_forcing, which the
# branch defines for a HydrostaticFreeSurfaceModel but not for a NestedModel, so all the shortwave went into the
# top cell's heat flux up to fix5_flux. Forward it to the child, unless the package already does.
if Base.unwrap_unionall(which(NumericalEarth.Oceans.get_radiative_forcing, (NumericalEarth.NestedModel,)).sig).parameters[2] === Any
    NumericalEarth.Oceans.get_radiative_forcing(nm::NumericalEarth.NestedModel) = NumericalEarth.Oceans.get_radiative_forcing(nm.child)
end

# ## Sea ice, nested in B-SOSE's
#
# ClimaSeaIce on the child grid. Ice crosses the open sides as in NumericalEarth's Arctic example: B-SOSE's
# thickness and concentration on inflow, ice let out but never pulled in, no snow brought in; it starts from
# B-SOSE's ice on start_date. B-SOSE's ice is its 5-day SIarea (ℵ) and SIheff (volume h·ℵ per cell area), placed at
# each window's centre (stamp − 2.5 days), regridded once: B-SOSE land takes its nearest B-SOSE ocean value within
# 6 cells (the coastlines differ), then bilinear. h = SIheff/SIarea; ℵ below 0.01 is open water.
#
# The parent's ice VELOCITY is B-SOSE's 5-day SIuice/SIvice (C-grid faces averaged to cell centres, then regridded
# the same way). NumericalEarth's boundary uses it to decide whether ice is entering or leaving at each boundary
# face (boundary_ice_velocity, NestedModels/sea_ice_open_boundaries.jl); where it is zero it falls back on the
# nest's surface ocean velocity. Until 2026-11-17 we passed zero, so the ocean decided, and the ice that B-SOSE
# drifts INTO the domain was mostly shut out: over two years 2Y_nested_bsose_ggl_hj_pr207 took in ~120 km³ through
# the west side against B-SOSE's ~580, and ~1150 through the east against ~1770, and lost 1079 km³ net through
# its sides against B-SOSE's 523 (tools/ice_side_transport.jl).
#
# That alone changed almost nothing (2Y_nested_bsose_ggl_hj_pr207_icevel: west inflow 150 km³, east 1210, net -1096),
# because NumericalEarth's boundary_ice_velocity (768ed1d) answers parent INFLOW with the nest's own ice velocity on
# the first interior face: ice entered only where the nest's ice already moved inward, and B-SOSE's direction only
# decided whether outward motion was blocked. This script replaces that function (below): where B-SOSE's ice moves
# inward, the boundary face takes the larger inward speed of B-SOSE's ice and the nest's; outflow, and sides without
# parent ice, are unchanged. Where B-SOSE pushes ice in and the nest's ice moves out, the two converge in the first
# interior row: watch h·ℵ there.
#
# Incremental remapping moves ℵ and volume together, so h stays bounded where ℵ is small (WENO inflated h at the
# 97E corner in fix2). _NOSLIP: no-slip coasts (header); MITgcm's default is free slip. No grounding: NumericalEarth turns on ClimaSeaIce's
# LandfastBasalStress, which pinned a 47 m pile in a shallow pocket up to fix6; MITgcm has it off.

# Same signature as NestedModels' own, so this definition replaces it; it must come before the sea ice boundary
# conditions are first used (GPU kernels compile at their first launch, after it). uᵉˣᵗ: parent (B-SOSE) normal ice
# velocity, or the nest's ocean band value where that is zero/NaN; uᴵ: the nest's ice velocity on the first interior
# face; inward: +1 on the west/south sides, -1 on the east/north.
@inline function NumericalEarth.NestedModels.boundary_ice_velocity(uᵢ, ℵ, uₒ, uᴵ, inward)
    uᵉˣᵗ = ifelse(isnan(uᵢ) | iszero(uᵢ), uₒ, uᵢ)
    uᵒᵘᵗ = ifelse(inward * uᴵ > 0, zero(uᴵ), uᴵ)
    uⁱⁿ  = inward * max(inward * uᵉˣᵗ, inward * uᴵ)
    uᵇ   = ifelse(inward * uᵉˣᵗ > 0, uⁱⁿ, uᵒᵘᵗ)
    return ifelse(isnan(ℵ) | iszero(ℵ), uᴵ, uᵇ)
end

# Stop here, not two years from now, if the replacement did not take.
let f = NumericalEarth.NestedModels.boundary_ice_velocity
    @assert f(0.2, 0.9, 0.0, 0.05, 1) == 0.2       # west: B-SOSE inflow faster than the interior → B-SOSE's speed
    @assert f(0.2, 0.9, 0.0, 0.3, 1) == 0.3        #       interior inflow faster → the interior's
    @assert f(0.2, 0.9, 0.0, -0.05, 1) == 0.2      #       interior outward → B-SOSE's inflow still enters
    @assert f(-0.2, 0.9, 0.0, -0.05, -1) == -0.2   # east: inflow is negative
    @assert f(-0.2, 0.9, 0.0, 0.05, 1) == 0.0      # outflow: unchanged (clamped)
    @assert f(0.2, NaN, 0.0, -0.05, 1) == -0.05    # no parent ice: unchanged
end

ice_file(token, year) = joinpath(BDIR, "$(token)_bsoseI156_$(year)_5day.nc")
const SNOW_RATIO_MAX = 1.0      # _SNOWIN: cap on B-SOSE's snow-to-ice volume ratio (thin edge ice can carry odd ratios)

function bsose_ice(first_date, last_date)
    ds = NCDataset(joinpath(BDIR, resolve_bsose_filename(BDIR, :surface_heat_flux, 156)))
    xc, yc = load_coord(ds, "XC", 1), load_coord(ds, "YC", 2)
    iB = let r = findall(x -> λ₁ - 1 <= x <= λ₂ + 1, xc); minimum(r):maximum(r) end
    jB = let r = findall(y -> φ₁ - 1 <= y <= φ₂ + 1, yc); minimum(r):maximum(r) end
    wetB = Float64.(coalesce.(ds["Depth"][iB, jB], 0.0)) .> 0
    close(ds)
    xs, ys = xc[iB], yc[jB]

    lin = LinearIndices(wetB)
    source = map(CartesianIndices(wetB)) do I
        best, d² = 0, Inf
        for di in -6:6, dj in -6:6
            J = I + CartesianIndex(di, dj)
            (checkbounds(Bool, wetB, J) && wetB[J] && di^2 + dj^2 < d²) || continue
            best, d² = lin[J], di^2 + dj^2
        end
        best
    end

    λc = λ₁ .+ ((1:Nx) .- 0.5) ./ SCALING
    φc = φC                                                  # _BSGRID: B-SOSE's own rows, so the bilinear weights are 0/1
    bracket(s, x) = (a = clamp(searchsortedlast(s, x), 1, length(s) - 1); (a, clamp((x - s[a]) / (s[a+1] - s[a]), 0, 1)))
    function stencil(A, a, wx, b, wy)
        num = den = 0.0
        for (di, w₁) in ((0, 1 - wx), (1, wx)), (dj, w₂) in ((0, 1 - wy), (1, wy))
            s = source[a+di, b+dj]
            s > 0 && (num += w₁ * w₂ * A[s]; den += w₁ * w₂)
        end
        return den > 0 ? num / den : 0.0
    end
    wet = zb .< 0
    regrid(A) = [wet[i, j] ? stencil(A, bracket(xs, λc[i])..., bracket(ys, φc[j])...) : 0.0 for i in 1:Nx, j in 1:Ny]

    # the run's years, and a neighbour year on disk so a run near New Year is still bracketed
    years = [y for y in year(first_date)-1:year(last_date)+1
             if year(first_date) <= y <= year(last_date) || isfile(ice_file("SIArea", y))]
    dates, ℵs, Vs = DateTime[], Matrix{Float64}[], Matrix{Float64}[]
    Us, Vels = Matrix{Float64}[], Matrix{Float64}[]
    for y in years, (token, names, out) in (("SIArea", ("SIarea", "SIArea", "SIAREA"), ℵs),
                                             ("SIHeff", ("SIheff", "SIHeff", "SIHEFF"), Vs),
                                             ("SIuice", ("SIuice", "SIUICE"), Us),
                                             ("SIvice", ("SIvice", "SIVICE"), Vels))
        ds = NCDataset(ice_file(token, y))
        name = first(filter(n -> haskey(ds, n), names))
        # MITgcm C grid: SIuice[i] is on the west face of cell i and SIvice[j] on the south face of cell j, so a
        # cell's centre value is the mean of its two faces (one more face read on the east / north side)
        A = if token == "SIuice"
            Uf = Float64.(coalesce.(ds[name][first(iB):last(iB)+1, jB, :], 0.0))
            0.5 .* (Uf[1:end-1, :, :] .+ Uf[2:end, :, :])
        elseif token == "SIvice"
            Vf = Float64.(coalesce.(ds[name][iB, first(jB):last(jB)+1, :], 0.0))
            0.5 .* (Vf[:, 1:end-1, :] .+ Vf[:, 2:end, :])
        else
            Float64.(coalesce.(ds[name][iB, jB, :], 0.0))
        end
        token == "SIArea" && append!(dates, DateTime.(ds["time"][:]) .- Hour(60))
        close(ds)
        append!(out, [regrid(A[:, :, n]) for n in axes(A, 3)])
    end
    length(Us) == length(Vels) == length(dates) ||
        error("B-SOSE ice: $(length(dates)) SIarea records but $(length(Us)) SIuice and $(length(Vels)) SIvice")
    (first(dates) <= first_date && last(dates) >= last_date) ||
        error("B-SOSE ice covers $(first(dates)) to $(last(dates)), not $first_date to $last_date")

    ℵ, V = stack(ℵs), stack(Vs)
    open_water = .!(ℵ .>= 0.01)
    ℵ[open_water] .= 0; V[open_water] .= 0
    clamp!(ℵ, 0, 1); V .= max.(V, 0)

    # _SNOWIN: B-SOSE's snow-to-ice volume ratio, monthly, at each month's centre (header)
    fi, fs = monthly_file("SIheff"), monthly_file("SIhsnow")
    (fi === nothing || fs === nothing) && error("_SNOWIN needs the monthly SIheff and SIhsnow files in $BDIR")
    rtimes, ratios = DateTime[], Matrix{Float64}[]
    NCDataset(fi) do di
        NCDataset(fs) do dsn
            ti = DateTime.(di["time"][:])
            DateTime.(dsn["time"][:]) == ti || error("the monthly SIheff and SIhsnow files hold different records")
            hname = first(filter(n -> haskey(di, n), ("SIheff", "SIHeff", "SIHEFF")))
            sname = first(filter(n -> haskey(dsn, n), ("SIhsnow", "SIHSNOW", "SIhSnow")))
            for (n, t) in enumerate(ti)
                m = t - Day(14)                                   # monthly stamps sit at the month's end
                centre = DateTime(year(m), month(m)) + Millisecond(daysinmonth(m) * 43_200_000)
                first(dates) - Day(45) <= centre <= last(dates) + Day(45) || continue
                Hm = regrid(Float64.(coalesce.(di[hname][iB, jB, n], 0.0)))
                Sm = regrid(Float64.(coalesce.(dsn[sname][iB, jB, n], 0.0)))
                push!(rtimes, centre)
                push!(ratios, map((h, s) -> h > 0.01 ? clamp(s / h, 0, SNOW_RATIO_MAX) : 0.0, Hm, Sm))
            end
        end
    end
    issorted(rtimes) || error("the monthly snow records are not in time order")
    (first(rtimes) <= first(dates) && last(rtimes) >= last(dates)) ||
        error("B-SOSE's monthly snow covers $(first(rtimes)) to $(last(rtimes)), not the 5-day ice's $(first(dates)) to $(last(dates))")
    ratio_at(d) = (a = clamp(searchsortedlast(rtimes, d), 1, length(rtimes) - 1);
                   w = clamp(Dates.value(d - rtimes[a]) / Dates.value(rtimes[a+1] - rtimes[a]), 0, 1);
                   (1 - w) .* ratios[a] .+ w .* ratios[a+1])
    Hs = stack([map((a, v) -> a >= 0.01 ? v / a : 0.0, ℵ[:, :, n], V[:, :, n]) .* ratio_at(d) for (n, d) in enumerate(dates)])
    @info @sprintf("B-SOSE snow (_SNOWIN): %d monthly SIhsnow/SIheff ratios, %s to %s; at the start the ratio is %.2f over the iced cells",
                   length(rtimes), Date(first(rtimes)), Date(last(rtimes)),
                   (r0 = ratio_at(first_date); iced = V[:, :, 1] .> 0.01; any(iced) ? sum(r0[iced] .* V[:, :, 1][iced]) / sum(V[:, :, 1][iced]) : NaN))
    return (; dates, ℵ, V, Hs, u = stack(Us), v = stack(Vels))
end

function parent_ice(ice)
    times = [Dates.value(d - start_date) / 1000 for d in ice.dates]       # seconds since start_date
    series(t) = FieldTimeSeries{Center, Center, Nothing}(child.grid, t; time_indexing = Clamp())
    h, ℵ = series(times), series(times)
    for n in eachindex(times)
        ℵⁿ, Vⁿ = ice.ℵ[:, :, n], ice.V[:, :, n]
        set!(ℵ[n], reshape(ℵⁿ, Nx, Ny, 1))
        set!(h[n], reshape(map((a, v) -> a >= 0.01 ? v / a : 0.0, ℵⁿ, Vⁿ), Nx, Ny, 1))
    end
    u, v = series(times), series(times)
    for n in eachindex(times)
        set!(u[n], reshape(ice.u[:, :, n], Nx, Ny, 1))
        set!(v[n], reshape(ice.v[:, :, n], Nx, Ny, 1))
    end
    hs = series(times)                                                       # _SNOWIN: snow per ice area
    for n in eachindex(times)
        set!(hs[n], reshape(ice.Hs[:, :, n], Nx, Ny, 1))
    end
    return (; h, ℵ, u, v, hs)
end

# _SNOWIN: the snow's open sides are set in set_snow_edges! (after the open-boundary callback below): ClimaSeaIce 0.7.4
# ignores any boundary condition given for the snow (header).

# ClimaSeaIce PR #207's face transport over 0.7.2's (src/clima_sea_ice_pr207.jl): the swept area equals the C-grid
# face flux. It took the coastal pile at 97E from 33 to 12 m in the GLORYS run (2Y_nested_glorys_hj_pr207).
include(joinpath(@__DIR__, "..", "src", "clima_sea_ice_pr207.jl"))

# _MELT: Hibler (1979)'s melt-area rule, 1/(2h) in place of ClimaSeaIce's ℵ/(2h) (header). The ONE change.
include(joinpath(@__DIR__, "..", "src", "clima_sea_ice_hibler_melt.jl"))

# _MITLEAD: the lead-closing rule (header). The ONE change from cpl_snowin.
const LEAD_CLOSING = :open_water
include(joinpath(@__DIR__, "..", "src", "clima_sea_ice_lead_closing.jl"))

# HERE the 17° ice-ocean turning angle (i156 SEAICE_waterTurnAngle). See the header.
using Oceananigans.Utils.KernelAbstractions: @kernel, @index     # KernelAbstractions is not a direct dependency
using Oceananigans.Operators: ℑxyᶠᶜᵃ, ℑxyᶜᶠᵃ
using Oceananigans.Utils: launch!
using NumericalEarth.SeaIces.ClimaSeaIce.SeaIceDynamics: SemiImplicitStress, StressBalanceFreeDrift, SeaIceMomentumEquation
import NumericalEarth.SeaIces.ClimaSeaIce.SeaIceDynamics: implicit_τx_coefficient, implicit_τy_coefficient,
                                                          explicit_τx, explicit_τy,
                                                          materialize_stress, update_external_stress!,
                                                          free_drift_u, free_drift_v
const SeaIceDynamicsModule = NumericalEarth.SeaIces.ClimaSeaIce.SeaIceDynamics

const WATER_TURN_ANGLE = 17.0      # degrees, i156 data.seaice SEAICE_waterTurnAngle
φ₂ < 0 || error("the turned ice-ocean stress takes sign(f) = -1 everywhere; this domain reaches φ = $φ₂")

# The stock drag (inner) turned by θ: cosθ scales it, ssinθ = sign(f) sin θ carries the cross term.
struct TurnedIceOceanStress{S, FT}
    inner :: S
    cosθ  :: FT
    ssinθ :: FT
end

materialize_stress(τ::TurnedIceOceanStress, grid) = TurnedIceOceanStress(materialize_stress(τ.inner, grid), τ.cosθ, τ.ssinθ)
update_external_stress!(τ::TurnedIceOceanStress, grid) = update_external_stress!(τ.inner, grid)
SeaIceDynamicsModule.Adapt.adapt_structure(to, τ::TurnedIceOceanStress) =
    TurnedIceOceanStress(SeaIceDynamicsModule.Adapt.adapt(to, τ.inner), τ.cosθ, τ.ssinθ)

# The cross terms, on the ice: -sign(f) sin θ D Δv at u points, +sign(f) sin θ D Δu at v points (seaice_lsr.F).
# The ocean's top flux (+ out of the ocean) is the force of the water on the ice, so the ocean adds the same terms.
@inline function turned_τx(i, j, k, grid, τ, clock, fields)
    D  = implicit_τx_coefficient(i, j, k, grid, τ.inner, clock, fields)    # ρ₀ Cᴰ |u_w - u_i| at the u point
    Δv = ℑxyᶠᶜᵃ(i, j, k, grid, τ.inner.vₑ) - ℑxyᶠᶜᵃ(i, j, k, grid, fields.v)
    return - τ.ssinθ * D * Δv
end

@inline function turned_τy(i, j, k, grid, τ, clock, fields)
    D  = implicit_τy_coefficient(i, j, k, grid, τ.inner, clock, fields)
    Δu = ℑxyᶜᶠᵃ(i, j, k, grid, τ.inner.uₑ) - ℑxyᶜᶠᵃ(i, j, k, grid, fields.u)
    return τ.ssinθ * D * Δu
end

@inline implicit_τx_coefficient(i, j, k, grid, τ::TurnedIceOceanStress, clock, fields) =
    τ.cosθ * implicit_τx_coefficient(i, j, k, grid, τ.inner, clock, fields)
@inline implicit_τy_coefficient(i, j, k, grid, τ::TurnedIceOceanStress, clock, fields) =
    τ.cosθ * implicit_τy_coefficient(i, j, k, grid, τ.inner, clock, fields)
@inline explicit_τx(i, j, k, grid, τ::TurnedIceOceanStress, clock, fields) =
    τ.cosθ * explicit_τx(i, j, k, grid, τ.inner, clock, fields) + turned_τx(i, j, k, grid, τ, clock, fields)
@inline explicit_τy(i, j, k, grid, τ::TurnedIceOceanStress, clock, fields) =
    τ.cosθ * explicit_τy(i, j, k, grid, τ.inner, clock, fields) + turned_τy(i, j, k, grid, τ, clock, fields)

# Free drift (marginal ice only) has a closed form for the untwisted drag alone: keep it.
const TurnedFreeDrift = StressBalanceFreeDrift{<:Any, <:TurnedIceOceanStress}
@inline free_drift_u(i, j, k, grid, f::TurnedFreeDrift, clock, fields) =
    free_drift_u(i, j, k, grid, StressBalanceFreeDrift(f.top_momentum_stress, f.bottom_momentum_stress.inner), clock, fields)
@inline free_drift_v(i, j, k, grid, f::TurnedFreeDrift, clock, fields) =
    free_drift_v(i, j, k, grid, StressBalanceFreeDrift(f.top_momentum_stress, f.bottom_momentum_stress.inner), clock, fields)

# The stock dynamics with its bottom stress swapped: every other setting (Cᴰ, EVP substeps, rheology, Coriolis, the
# ocean tilt, no basal stress) is the stock one.
stock_dynamics = NumericalEarth.SeaIces.sea_ice_dynamics(child.grid, ocean; basal_stress = nothing)
ice_dynamics = let d = stock_dynamics, FT = eltype(child.grid)
    d.external_momentum_stresses.bottom isa SemiImplicitStress ||
        error("the stock ice-ocean stress is not a SemiImplicitStress: recheck the turning against NumericalEarth")
    turned   = TurnedIceOceanStress(d.external_momentum_stresses.bottom, FT(cosd(WATER_TURN_ANGLE)), FT(-sind(WATER_TURN_ANGLE)))
    stresses = (top = d.external_momentum_stresses.top, bottom = turned)
    SeaIceMomentumEquation(d.coriolis, d.rheology, d.auxiliaries, d.solver,
                           StressBalanceFreeDrift(stresses.top, turned), stresses,
                           d.basal_stress, d.free_surface, d.minimum_concentration, d.minimum_mass)
end
parent_sea_ice_state = parent_ice(bsose_ice(start_date, end_date))
sea_ice = nested_sea_ice_simulation(ocean, parent_sea_ice_state;
                                    advection = IncrementalRemapping(),
                                    lateral_boundary_condition = :no_slip,       # ignored in the nest (header)
                                    boundary_conditions = (u = FieldBoundaryConditions(immersed = ValueBoundaryCondition(0)),
                                                           v = FieldBoundaryConditions(immersed = ValueBoundaryCondition(0))),
                                    dynamics = ice_dynamics)
# _NOSLIP: ClimaSeaIce must see NoSlip on the coast, and the open sides must still be NumericalEarth's inflow condition
let U = sea_ice.model.velocities.u.boundary_conditions, V = sea_ice.model.velocities.v.boundary_conditions
    slip = NumericalEarth.SeaIces.ClimaSeaIce.Rheologies.lateral_boundary_condition(U.immersed, V.immersed)
    slip isa NumericalEarth.SeaIces.ClimaSeaIce.Rheologies.NoSlip ||
        error("the sea-ice coast is $(typeof(slip)), not NoSlip: immersed u $(typeof(U.immersed)), v $(typeof(V.immersed))")
    for (name, bcs, side) in (("u", U, :west), ("u", U, :east), ("v", V, :north))   # the south is the coast
        t = string(typeof(getproperty(bcs, side)))
        occursin("SeaIceBoundaryVelocity", t) ||
            error("sea-ice $name at the $side side is $t, not NumericalEarth's open-boundary inflow: the merge dropped it")
    end
    @info "sea ice: no-slip coasts (ClimaSeaIce sees $(typeof(slip))), open sides kept"
end
let d = sea_ice.model.dynamics
    d.external_momentum_stresses.bottom isa TurnedIceOceanStress && d.free_drift.bottom_momentum_stress isa TurnedIceOceanStress ||
        error("the sea-ice model lost the turned ice-ocean stress")
end
@info @sprintf("ice-ocean drag turned by %.0f° (sign(f) = -1), on the ice and on the ocean", WATER_TURN_ANGLE)

# As panarctic.jl: ℵ in [0, 1], h ≥ 0, and thickness and concentration both zero or both positive
let h = Array(interior(sea_ice.model.ice_thickness)), ℵ = Array(interior(sea_ice.model.ice_concentration))
    clamp!(ℵ, 0, 1)
    h .= max.(h, 0)
    no_ice = (h .== 0) .| (ℵ .== 0)
    h[no_ice] .= 0
    ℵ[no_ice] .= 0
    set!(sea_ice.model, h = h, ℵ = ℵ)
end

# _SNOWIN: start the snow from B-SOSE's (header), only on ice, never negative
sea_ice.model.snow_thickness === nothing && error("the sea-ice model has no snow")
set!(sea_ice.model, hs = parent_sea_ice_state.hs[Oceananigans.Units.Time(sea_ice.model.clock.time)])   # not Dates.Time
let h = Array(interior(sea_ice.model.ice_thickness)), hs = Array(interior(sea_ice.model.snow_thickness))
    hs .= ifelse.(h .> 0, max.(coalesce.(hs, 0.0), 0.0), 0.0)
    hs[.!isfinite.(hs)] .= 0
    set!(sea_ice.model, hs = hs)
end

cell_area = repeat(permutedims(BSG.areas(1 / SCALING)), Nx)          # _BSGRID: from the faces
let h = Array(interior(sea_ice.model.ice_thickness))[:, :, 1], ℵ = Array(interior(sea_ice.model.ice_concentration))[:, :, 1]
    @info @sprintf("sea ice from B-SOSE: area %.2f 10⁶ km², volume %.0f km³, h up to %.1f m",
                   sum(ℵ .* cell_area) / 1e12, sum(h .* ℵ .* cell_area) / 1e9, maximum(h))
    hs = Array(interior(sea_ice.model.snow_thickness))[:, :, 1]
    snow_volume = sum(hs .* ℵ .* cell_area) / 1e9
    @info @sprintf("snow from B-SOSE (_SNOWIN): volume %.0f km³ (%.2f of the ice's), hs up to %.2f m",
                   snow_volume, snow_volume / max(sum(h .* ℵ .* cell_area) / 1e9, eps()), maximum(hs))
    snow_volume > 0 || error("_SNOWIN: the start snow is zero")
end

# ## Atmosphere and coupled model
#
# ERA5 yearly single-level files, cropped to the box + 1° (tools/download_era5_ncar.jl), from an hour before
# the start to an hour after the end: ERA5 values are means over the hour ending at their stamp. Mean sea level
# pressure, not surface pressure, which over the ice sheet acts like a sea level step of several metres.

era5 = (; dataset = ERA5YearlySingleLevel(), start_date = start_date - Hour(1), end_date = end_date + Hour(1),
          region = BoundingBox(longitude = (λ₁ - 1, λ₂ + 1), latitude = (φ₁ - 1, φ₂ + 1)),
          dir = so_data_path("era5"))

missing_era5 = [path for name in (:eastward_velocity, :northward_velocity, :temperature, :dewpoint_temperature,
                                  :mean_sea_level_pressure, :total_precipitation, :snowfall,
                                  :downwelling_shortwave_radiation, :downwelling_longwave_radiation)
                for path in unique(metadata_path(Metadata(name; era5...))) if !isfile(path)]
isempty(missing_era5) || error("Missing ERA5 files (run tools/download_era5_ncar.jl):\n  " * join(missing_era5, "\n  "))

atmosphere = ERA5PrescribedAtmosphere(ARCH; era5..., pressure = :mean_sea_level_pressure)
radiation  = ERA5PrescribedRadiation(ARCH; era5...)

# HERE the open-water turbulent fluxes are Large & Yeager (2004), MITgcm EXF's bulk formulae: the neutral drag polynomial
# with its Stanton and Dalton numbers and stability corrections, five fixed iterations as in NumericalEarth's own test
# (test/test_coefficient_based_fluxes.jl). The air-ice fluxes keep NumericalEarth's default. See the header.
atmosphere_ocean_fluxes = CoefficientBasedFluxes(transfer_coefficients = LargeYeagerTransferCoefficients(),
                                                 solver_stop_criteria = FixedIterations(5))
# _MITMELT 1: B-SOSE's ocean-to-ice heat flux (header)
include(joinpath(@__DIR__, "..", "src", "mitgcm_ice_ocean_heat.jl"))
coupled_model = OceanSeaIceModel(ocean, sea_ice; atmosphere, radiation, atmosphere_ocean_fluxes,
                                 sea_ice_ocean_heat_flux = mitgcm_ice_ocean_heat_flux(sea_ice))
check_mitgcm_ice_ocean_heat(coupled_model)
connect_lead_closing!(coupled_model)   # the lead-closing rule (header)
coupled_model.interfaces.atmosphere_ocean_interface.formulation.turbulent_fluxes isa CoefficientBasedFluxes ||
    error("the coupler is not using the Large & Yeager fluxes over open water")
@info "air-sea fluxes: Large & Yeager (2004) over open water (CoefficientBasedFluxes), similarity theory over ice"

# HERE the ocean side of the turning: the stock kernel writes -λ uⁱ with λ = D cos θ; add the cross term after it.
# A method on this coupled model's concrete type, so nothing else dispatches to it; the stock 1-argument method
# does exactly the first call below. TURN_CALLS proves it runs (daily log).
using NumericalEarth.EarthSystemModels.InterfaceComputations: InterfaceComputations, interface_kernel_parameters

@kernel function _add_turned_ice_ocean_stress!(fluxes, grid, uⁱ, vⁱ, τ)
    i, j = @index(Global, NTuple)
    k = size(grid, 3)
    fields = (; u = uⁱ, v = vⁱ)
    @inbounds begin
        fluxes.x_momentum[i, j, 1] += turned_τx(i, j, k, grid, τ, nothing, fields)
        fluxes.y_momentum[i, j, 1] += turned_τy(i, j, k, grid, τ, nothing, fields)
    end
end

const TURN_CALLS = Ref(0)
const TurnedCoupledModel = typeof(coupled_model)

function InterfaceComputations.compute_sea_ice_ocean_fluxes!(cm::TurnedCoupledModel)
    interface = cm.interfaces.sea_ice_ocean_interface
    InterfaceComputations.compute_sea_ice_ocean_fluxes!(interface, cm.ocean, cm.sea_ice, cm.interfaces.ocean_properties)
    ice  = cm.sea_ice.model
    grid = ice.grid
    launch!(architecture(grid), grid, interface_kernel_parameters(grid), _add_turned_ice_ocean_stress!,
            interface.fluxes, grid, ice.velocities.u, ice.velocities.v, ice.dynamics.external_momentum_stresses.bottom)
    TURN_CALLS[] += 1
    return nothing
end

# _MITMELT 2: shortwave through bare ice (header). SW_CALLS is logged daily with the turning.
include(joinpath(@__DIR__, "..", "src", "ice_shortwave_transmission.jl"))

NumericalEarth.Oceans.get_radiative_forcing(ocean) isa NumericalEarth.Oceans.TwoColorRadiation ||
    error("the coupler does not see the child's TwoColorRadiation: the shortwave would all go into the top cell")

# As panarctic.jl: warn about statically unstable faces (N² < -1e-6 s⁻² between wet cells) in the initial state
let cpu_grid = on_architecture(CPU(), child.grid)
    wet = [!immersed_inactive_node(i, j, k, cpu_grid, Center(), Center(), Center()) for i in 1:Nx, j in 1:Ny, k in 1:Nz]
    b = Field(Oceananigans.Models.buoyancy_operation(child))
    compute!(b)
    N² = Array(interior(compute!(Field(∂z(b)))))
    unstable = [(i, j, k) for i in 1:Nx, j in 1:Ny, k in 2:Nz if wet[i, j, k-1] && wet[i, j, k] && N²[i, j, k] < -1e-6]
    if isempty(unstable)
        @info "initial state: gravitationally stable (no N² < -1e-6 s⁻² between wet cells)"
    else
        @warn "initial state: $(length(unstable)) faces with N² < -1e-6 s⁻²; the five most unstable (i, j, k):"
        for c in first(sort(unstable, by = c -> N²[c...]), 5)
            @warn @sprintf("   %s at %.2fE %.2fS, N² = %.2e s⁻²", c, λ₁ + (c[1] - 0.5) / SCALING, -φC[c[2]], N²[c...])
        end
    end
end

# ## Simulation
#
# From 1 minute, the wizard lengthens Δt by at most 10% every 10 iterations, up to Δt_max, holding the HORIZONTAL
# Courant number at CFL for the faster of the ocean and the ice. Horizontal only: Oceananigans' own timescale adds
# w/Δz, which limited our earlier runs' Δt although vertical advection is implicit where it matters (w is passed as
# a ZeroField). The ocean's is per cell; the ice's is conservative, its fastest u and v over the smallest cell
# (incremental remapping needs an ice Courant number below one; 2Y_nested_seaice_full's ice outran Δt and grew to
# 10⁶ m). A NaN anywhere stops the run, and so does ice volume h·ℵ above 50 m.

simulation = Simulation(coupled_model; Δt = 1minutes, stop_time = Dates.value(end_date - start_date) / 1000)

Δx_min = minimum_xspacing(child.grid.underlying_grid)
Δy_min = minimum_yspacing(child.grid.underlying_grid)
ocean_timescale() = Oceananigans.Advection.cell_advection_timescale(child.grid,
                        (child.velocities.u, child.velocities.v, Oceananigans.Fields.ZeroField()))
function ice_timescale()
    uᵢ, vᵢ = sea_ice.model.velocities
    inverse = maximum(abs, uᵢ) / Δx_min + maximum(abs, vᵢ) / Δy_min
    return inverse > 0 ? 1 / inverse : Inf
end
wizard = TimeStepWizard(; cfl = CFL, max_change = 1.1, max_Δt = Δt_max, min_Δt = 1,
                        cell_advection_timescale = _ -> min(ocean_timescale(), ice_timescale()))
simulation.callbacks[:wizard] = Callback(wizard, IterationInterval(10))

simulation.callbacks[:nan_checker] =
    Callback(NaNChecker(fields = merge(child.velocities, child.tracers,
                                       (; h = sea_ice.model.ice_thickness, ℵ = sea_ice.model.ice_concentration)),
                        erroring = true), IterationInterval(1))

function check_ice_volume(sim)
    v = maximum(interior(sea_ice.model.ice_thickness) .* interior(sea_ice.model.ice_concentration))
    v > 50 && error(@sprintf("sea ice volume %.1f m (h·ℵ) on day %.1f: the ice is blowing up", v, time(sim) / 86400))
    return nothing
end
simulation.callbacks[:ice_volume] = Callback(check_ice_volume, IterationInterval(10))

# ## Sea-ice open boundaries, stepped
#
# What Oceananigans' ocean time stepper does for its own open boundaries, done for the sea ice after every step: cache the
# exterior (halo) state of h, ℵ and the snow thickness, then step it (TracerReservoir: toward B-SOSE's value at the
# current time where ice flows in, toward the interior where it flows out, over the scheme's length scales, with the
# sea ice's own velocities as the advecting flow). ClimaSeaIce 0.7.2 never calls these, so without this the exterior
# stays at start_date's (see the header). The next step's advection reads the updated halo: the halo fill leaves an
# open boundary's exterior state alone, so nothing overwrites it in between.
#
# The land test. TracerReservoir zeroes the halo where the first interior cell is land, testing level k of the field. For
# a surface field (z location Nothing, as h, ℵ and snow are) k is 1, the ocean grid's bottom level, so the halo was zeroed
# almost everywhere (see the header). These two methods test the top level instead; 3-D fields (the ocean's tracers)
# keep Oceananigans' own method. They must exist before the boundary kernels first launch (the callback below, on the
# first step); the assertion checks that they are the ones dispatched to.
import Oceananigans.BoundaryConditions: immersed_boundary_point
using Oceananigans.BoundaryConditions: normal_index, West, East, South, North
using Oceananigans.ImmersedBoundaries: immersed_peripheral_node
@inline immersed_boundary_point(side::Union{West, East}, loc::Tuple{Any, Any, Nothing}, grid, j, k) =
    immersed_peripheral_node(normal_index(side, Center(), grid.Nx, 1), j, grid.Nz, grid, Center(), loc[2], Center())
@inline immersed_boundary_point(side::Union{South, North}, loc::Tuple{Any, Any, Nothing}, grid, i, k) =
    immersed_peripheral_node(i, normal_index(side, Center(), grid.Ny, 1), grid.Nz, grid, loc[1], Center(), Center())
@assert which(immersed_boundary_point, Tuple{East, Tuple{Center, Center, Nothing}, typeof(sea_ice.model.grid), Int, Int}).module == @__MODULE__

const ICE_OBC_FIELDS = (; h = sea_ice.model.ice_thickness, ℵ = sea_ice.model.ice_concentration,
                          hs = sea_ice.model.snow_thickness)
function step_sea_ice_open_boundaries!(sim)
    model = sea_ice.model
    model_fields = Oceananigans.fields(model)          # holds the ice velocities u, v the reservoir advects with
    cache_boundary_conditions!(ICE_OBC_FIELDS, model.clock, model_fields)
    step_boundary_conditions!(ICE_OBC_FIELDS, model.clock, model_fields, sim.Δt)
    return nothing
end
simulation.callbacks[:sea_ice_open_boundaries] = Callback(step_sea_ice_open_boundaries!, IterationInterval(1))

# _SNOWIN 2: snow on the ice entering at the open sides (header). The snow's halo copies the edge cell, so the edge cell
# of every open side gets B-SOSE's snow-to-ice ratio (hs/h of the parent series, where its h > 1 cm, capped at
# SNOW_RATIO_MAX) times the run's own h there; ice moving in then carries B-SOSE's snow. Outflowing edge cells get the
# same ratio: one cell deep, it only sets what the leaving ice takes with it.
const SNOW_EDGE_EVERY = 10
const OPEN_SIDES = Tuple(keys(ocean.model.exchanger.bands))
edge_slices(side) = side === :west ? (1:1, 1:Ny) : side === :east ? (Nx:Nx, 1:Ny) :
                    side === :south ? (1:Nx, 1:1) : (1:Nx, Ny:Ny)
const SNOW_EDGE_CALLS = Ref(0)
function set_snow_edges!(sim)
    t   = Oceananigans.Units.Time(sea_ice.model.clock.time)        # not Dates.Time
    hsB = view(interior(parent_sea_ice_state.hs[t]), :, :, 1)
    hB  = view(interior(parent_sea_ice_state.h[t]), :, :, 1)
    hs  = view(interior(sea_ice.model.snow_thickness), :, :, 1)
    h   = view(interior(sea_ice.model.ice_thickness), :, :, 1)
    for side in OPEN_SIDES
        I, J = edge_slices(side)
        b = view(hB, I, J)
        view(hs, I, J) .= min.(view(hsB, I, J) ./ max.(b, 0.01), SNOW_RATIO_MAX) .* (b .> 0.01) .* view(h, I, J)
    end
    SNOW_EDGE_CALLS[] += 1
    return nothing
end
simulation.callbacks[:snow_edges] = Callback(set_snow_edges!, IterationInterval(SNOW_EDGE_EVERY))

function log_snow_edges(sim)
    SNOW_EDGE_CALLS[] > 0 || error("_SNOWIN: set_snow_edges! never ran: ice enters the sides without B-SOSE's snow")
    hs = top_level(sea_ice.model.snow_thickness); h = top_level(sea_ice.model.ice_thickness)
    ℵ = top_level(sea_ice.model.ice_concentration)
    parts = String[]
    for side in OPEN_SIDES
        I, J = edge_slices(side); n = length(I) * length(J)
        push!(parts, @sprintf("%s hs·ℵ %.3f m, h·ℵ %.3f m", side, sum(hs[I, J] .* ℵ[I, J]) / n, sum(h[I, J] .* ℵ[I, J]) / n))
    end
    @info @sprintf("snow edges day %.1f (%d calls): ", time(sim) / 86400, SNOW_EDGE_CALLS[]) * join(parts, " | ")
    return nothing
end
simulation.callbacks[:snow_edge_log] = Callback(log_snow_edges, TimeInterval(1days))

# Once a day: the mean ℵ and h·ℵ just outside the west and east sides (the halo the boundary step sets). In the frozen
# runs these never changed; here they should follow B-SOSE's seasons (little ice at 90E in March, more by winter).
function log_sea_ice_open_boundaries(sim)
    ℵ = Array(parent(sea_ice.model.ice_concentration.data)); h = Array(parent(sea_ice.model.ice_thickness.data))
    Hx, Hy = Oceananigans.Grids.halo_size(sea_ice.model.grid)[1:2]
    J = Hy+1:Hy+Ny
    w, e = Hx, Hx + Nx + 1                              # i = 0 and i = Nx + 1 in the parent array
    @info @sprintf("ice OBC day %.1f: west halo ℵ %.3f, h·ℵ %.3f m | east halo ℵ %.3f, h·ℵ %.3f m", time(sim) / 86400,
                   sum(ℵ[w, J, 1]) / Ny, sum(h[w, J, 1] .* ℵ[w, J, 1]) / Ny, sum(ℵ[e, J, 1]) / Ny, sum(h[e, J, 1] .* ℵ[e, J, 1]) / Ny)
    # B-SOSE has ice at the east side's coast all year; a halo still empty after 10 days is the _iceobc failure again
    time(sim) >= 10days && iszero(sum(ℵ[w, J, 1])) && iszero(sum(ℵ[e, J, 1])) &&
        error("the sea-ice halo is still exactly zero on day 10: no ice can enter through the sides (see the header)")
    return nothing
end
simulation.callbacks[:sea_ice_obc_log] = Callback(log_sea_ice_open_boundaries, TimeInterval(1days))

# Once a day: how often the ocean-side hook ran, and the mean ice v on the 65S v-faces where h·ℵ > 0.01 m
# (B-SOSE Jun-Oct ~0.4 cm/s; the untwisted runs 2.9).
const J65 = argmin(abs.(BSG.faces .+ 65))       # _BSGRID: the v-face row nearest 65S
function log_turning(sim)
    TURN_CALLS[] > 0 || error("the turned ice-ocean stress hook never ran: the ocean gets the stock, untwisted stress")
    v  = Array(interior(sea_ice.model.velocities.v))[:, J65, 1]
    hℵ = top_level(sea_ice.model.ice_thickness) .* top_level(sea_ice.model.ice_concentration)
    iced = 0.5 .* (hℵ[:, J65 - 1] .+ hℵ[:, J65]) .> 0.01
    @info @sprintf("ice-ocean turning day %.1f: hook ran %d times since the last log | 65S ice v %.2f cm/s over %d iced faces",
                   time(sim) / 86400, TURN_CALLS[], any(iced) ? 100 * sum(v[iced]) / count(iced) : NaN, count(iced))
    TURN_CALLS[] = 0
    # _MITMELT 2: the transmitted shortwave hook ran, and how much it passed (domain mean over the ice, W/m²)
    SW_CALLS[] > 0 || error("the shortwave-through-ice hook never ran: the ice keeps all of its shortwave")
    h, ℵ = top_level(sea_ice.model.ice_thickness), top_level(sea_ice.model.ice_concentration)
    hs, I = top_level(sea_ice.model.snow_thickness), top_level(coupled_model.radiation.interface_fluxes.sea_ice.downwelling_shortwave)
    bare = (h .> 0) .& (ℵ .> 0) .& (hs .< ICE_SW_BARE_SNOW)
    F = ifelse.(bare, -ICE_SW_FRACTION .* exp.(-ICE_SW_EXTINCTION .* h) .* I .* ℵ, 0.0)
    @info @sprintf("shortwave through ice day %.1f: hook ran %d times | now %.1f W/m² mean over iced cells, %.0f max; bare ice in %d of %d iced cells",
                   time(sim) / 86400, SW_CALLS[], count(ℵ .> 0) > 0 ? sum(F) / count(ℵ .> 0) : 0.0, maximum(F), count(bare), count(ℵ .> 0))
    SW_CALLS[] = 0
    return nothing
end

# Once per output interval, on the CPU (the top level and the ice, ~2 MB): surface S and T over wet cells, and the
# fastest surface ocean, the fastest ice and the largest h·ℵ, each with its place.
wet_top = Array(child.grid.immersed_boundary.bottom_height[1:Nx, 1:Ny, 1]) .< 0
centred(A) = (A = size(A, 1) == Nx + 1 ? 0.5 .* (A[1:end-1, :] .+ A[2:end, :]) : A;
              size(A, 2) == Ny + 1 ? 0.5 .* (A[:, 1:end-1] .+ A[:, 2:end]) : A)
top_level(f) = Array(view(interior(f), :, :, size(interior(f), 3)))
place(I) = @sprintf("%.1fE %.1fS", λ₁ + (I[1] - 0.5) / SCALING, -φC[min(I[2], Ny)])
wet_extrema(A) = extrema(A[wet_top])

wall_time = Ref(time_ns())
function progress(sim)
    S, T = top_level(child.tracers.S), top_level(child.tracers.T)
    sₒ = ifelse.(wet_top, hypot.(centred(top_level(child.velocities.u)), centred(top_level(child.velocities.v))), 0.0)
    sᵢ = ifelse.(wet_top, hypot.(centred(top_level(sea_ice.model.velocities.u)), centred(top_level(sea_ice.model.velocities.v))), 0.0)
    hℵ = ifelse.(wet_top, top_level(sea_ice.model.ice_thickness) .* top_level(sea_ice.model.ice_concentration), 0.0)
    Iₒ, Iᵢ, Iₕ = argmax(sₒ), argmax(sᵢ), argmax(hℵ)
    @info @sprintf("day %.1f, iter %d, Δt %.1f min | surface S (%.2f, %.2f), T (%.2f, %.2f) | ocean %.2f m/s at %s, max |w| %.1e, CFL %.2f | ice %.2f m/s at %s, CFL %.2f | max h·ℵ %.2f m at %s | wall %s",
                   time(sim) / 86400, iteration(sim), sim.Δt / 60, wet_extrema(S)..., wet_extrema(T)...,
                   sₒ[Iₒ], place(Iₒ), maximum(abs, child.velocities.w), sim.Δt / ocean_timescale(),
                   sᵢ[Iᵢ], place(Iᵢ), sim.Δt / ice_timescale(), hℵ[Iₕ], place(Iₕ),
                   prettytime(1e-9 * (time_ns() - wall_time[])))
    wall_time[] = time_ns()
    return nothing
end
simulation.callbacks[:progress] = Callback(progress, TimeInterval(output_interval))
simulation.callbacks[:turning_log] = Callback(log_turning, TimeInterval(1days))
simulation.callbacks[:lead_closing_log] = Callback(log_lead_closing, TimeInterval(1days))

# ## Output
#
# The files and attributes of sowinwarp_nested.jl, written off the child (the nest's prognostic state):
#   _surface.nc        u, v, T, S at the top level, daily
#   _midlon.nc         u, v, T, S on the 120°E section, daily
#   _free_surface.nc   η, daily
#   _surface_fluxes.nc what the coupler gives the ocean, daily means: heat_flux (°C m/s), ice_salt_flux
#                      (g/kg m/s), both + out of the ocean; freshwater_flux (m/s, + into the ocean); shortwave
#                      (W/m², negative down). The Hammond & Jones forcing is not in them.
#   _eke.nc            30-day means of u, v, T, S, uu, vv at cell centres, full depth
#   _sea_ice.nc        h, ℵ, snow, ice u and v, daily
#   _sea_ice_fluxes.nc the sea ice heat and mass budget, daily means (below)
#   _z105.nc, _z200.nc u, v, T, S on one level, daily snapshots: the 100-110 m cell and the 190-210 m cell

u, v, w = child.velocities
T, S = child.tracers.T, child.tracers.S

output_metadata = Dict("run_name" => RUN_NAME, "start_date" => string(start_date), "end_date" => string(end_date),
                "dataset" => "BSOSE",
                "setup" => "examples/cpl_turn17_ne6e6.jl (NumericalEarth 6e6d5389, Oceananigans 0.118.3, ClimaSeaIce 0.7.4)",
                "boundaries" => "one-way nest in B-SOSE monthly (NumericalEarth nested_ocean_simulation), parent eta without the inverse barometer and without B-SOSE's sea-ice load (+(910 SIheff + 330 SIhsnow)/1027); the child's own inverse barometer added at the faces (NumericalEarth), the child forced by ERA5 sea-level pressure",
                "atmosphere" => "ERA5 (NCAR ds633.0), mean_sea_level_pressure",
                "air_sea_fluxes" => "Large & Yeager 2004 over open water (CoefficientBasedFluxes, LargeYeagerTransferCoefficients, 5 fixed iterations); NumericalEarth default similarity theory over ice",
                "sea_ice" => "ClimaSeaIce, IncrementalRemapping with ClimaSeaIce PR #207's face transport, no-slip coasts, started from B-SOSE SIarea/SIheff; snow started from and relaxed at the open sides to B-SOSE's (monthly SIhsnow/SIheff x the 5-day h, _SNOWIN); B-SOSE SIuice/SIvice decide inflow at the open sides and set its speed (the larger inward of B-SOSE's and the interior's), " *
                             "open sides take B-SOSE 5-day ice (nested_sea_ice_simulation open boundaries)",
                "coastal_freshwater" => "constant, from coastal_freshwater_hj.nc (Hammond & Jones 2016)",
                "closure" => "CATKE (NumericalEarth default, for GGL90) + Laplacian 10 m2/s horizontal + nu_z 1e-3 / kappa_z 1e-5 vertical (nu_z B-SOSE Table 1; kappa_z inferred from i156 DFrI, tools/single_column_bsose.jl)",
                "ice_grounding" => "off (basal_stress = nothing)",
                "ice_lead_closing" => "MITgcm: d(area) = max(0, open-water growth)/HO, HO 0.5 m, open-water growth = frazil (seaice_growth.F, areaGainFormula 1); area loss min(0, growth - frazil)/(2h); hc 0.05 kept for consolidation (src/clima_sea_ice_lead_closing.jl, :open_water)",
                "ice_melt_area" => "Hibler (1979): d(area) = d(volume)/(2h) (src/clima_sea_ice_hibler_melt.jl)",
                "ice_ocean_heat" => "B-SOSE McPhee flux: 3.86e-5 m/s over the whole iced cell, capped at the cell's ice in 1 h (src/mitgcm_ice_ocean_heat.jl)",
                "ice_shortwave" => "0.30 exp(-1.5 h) of the absorbed shortwave through bare ice to the ocean (src/ice_shortwave_transmission.jl)",
                "ice_ocean_turning" => "17 degrees (i156 SEAICE_waterTurnAngle), MITgcm seaice_lsr.F form, on the ice and the ocean; cos part implicit, sin part explicit",
                "bathymetry" => "B-SOSE i156 Depth (grid.nc), area-aggregated",
                "penetrating_shortwave" => "yes: TwoColorRadiation fed by the coupler",
                "vertical_coordinate" => "static z, B-SOSE i156's 52 levels")

ocean.output_writers[:surface] = NetCDFWriter(child, (; u, v, T, S);
                                              filename = joinpath(RUN_OUTPUT, "$(RUN_NAME)_surface.nc"),
                                              schedule = TimeInterval(output_interval),
                                              indices = (:, :, Nz),
                                              global_attributes = output_metadata, overwrite_files = true)

ocean.output_writers[:mid_lon] = NetCDFWriter(child, (; u, v, T, S);
                                              filename = joinpath(RUN_OUTPUT, "$(RUN_NAME)_midlon.nc"),
                                              schedule = TimeInterval(output_interval),
                                              indices = (div(Nx, 2), :, :),
                                              global_attributes = output_metadata, overwrite_files = true)

# η sits at (Center, Center, Face) on one level (k = Nz + 1), which NetCDFWriter cannot write. Up to _mitbulk_mar it was
# written as Field(Average(η, dims = 3)), which divides the surface value by the whole wet column: the files held
# η Δz_top / H (tools/front_position.jl rebuilds it). Here a kernel operation at (Center, Center, Nothing) reads the top
# face from η's data array directly. Tested in Oceananigans 0.117.2 with split-explicit and implicit free surfaces on a
# partial-cell immersed grid: written = η to Float32 precision (the Average version gave 0.21 η there, = Δz_top / H).
@inline surface_displacement(i, j, k, grid, η) = @inbounds η[i, j, grid.Nz + 1]
η_surface = Field(KernelFunctionOperation{Center, Center, Nothing}(surface_displacement, child.grid, child.free_surface.displacement.data))
ocean.output_writers[:free_surface] = NetCDFWriter(child, (; η = η_surface);
                                                   filename = joinpath(RUN_OUTPUT, "$(RUN_NAME)_free_surface.nc"),
                                                   schedule = TimeInterval(output_interval),
                                                   global_attributes = output_metadata, overwrite_files = true)

fluxes = coupled_model.interfaces.net_fluxes.ocean
surface_fluxes = (; heat_flux = fluxes.T, ice_salt_flux = fluxes.S, freshwater_flux = fluxes.η,
                    shortwave = coupled_model.radiation.interface_fluxes.ocean.downwelling_shortwave)
ocean.output_writers[:surface_fluxes] =
    NetCDFWriter(child, surface_fluxes;
                 filename = joinpath(RUN_OUTPUT, "$(RUN_NAME)_surface_fluxes.nc"),
                 schedule = AveragedTimeInterval(output_interval, window = output_interval),
                 global_attributes = merge(output_metadata, Dict(
                     "flux_convention" => "kinematic, positive OUT of the ocean, except freshwater_flux (+ into the ocean) and shortwave (W/m2, negative down)",
                     "shortwave_in_heat_flux" => "no",
                     "salt_flux_seen_by_ocean" => "ice_salt_flux + S_top * freshwater_flux, S_top from the surface file",
                     "averaging_window_seconds" => Float64(output_interval))),
                 overwrite_files = true)

# The sea ice's heat and mass budget, daily means, for tools/ice_growth_budget.jl: what grows and melts the ice, the
# air above or the ocean below. Every heat flux is W/m², POSITIVE UPWARD (ClimaSeaIce's convention: the slab's
# volume tendency is (top - bottom)/(ρᵢ L), so a positive top flux grows ice and a positive bottom flux melts it).
#   top_heat         net air-ice flux the slab sees, sensible + latent + longwave + absorbed shortwave, × ℵ (per cell area)
#   sensible_heat, latent_heat                  its turbulent parts, per ICE area (not × ℵ)
#   upwelling_longwave, absorbed_longwave, absorbed_shortwave   its radiative parts, per ICE area (absorbed ones < 0)
#   interface_heat   ocean -> ice at the ice base, × ℵ (> 0 melts the ice from below)
#   frazil_heat      heat the ice takes from water cooled below freezing, per cell area (< 0: frazil ice forms)
#   ice_mass_tendency    ρᵢ ∂(h ℵ)/∂t from thermodynamics alone, kg m⁻² s⁻¹ per cell area (the advection is NOT in it)
#   snow_mass_tendency   the same for snow;  snowfall  the snowfall the ice receives, kg m⁻² s⁻¹
# All but the mass tendencies are the coupler's own fields; the mass tendencies are ClimaSeaIce's.
ice_ocean = coupled_model.interfaces.sea_ice_ocean_interface.fluxes
air_ice   = coupled_model.interfaces.atmosphere_sea_ice_interface.fluxes
ice_top   = coupled_model.interfaces.net_fluxes.sea_ice.top
ice_radiation = coupled_model.radiation.interface_fluxes.sea_ice
ice_mass  = sea_ice.model.mass_fluxes
sea_ice_fluxes = (; top_heat = ice_top.heat,
                    sensible_heat = air_ice.sensible_heat, latent_heat = air_ice.latent_heat,
                    upwelling_longwave = ice_radiation.upwelling_longwave,
                    absorbed_longwave = ice_radiation.downwelling_longwave,
                    absorbed_shortwave = ice_radiation.downwelling_shortwave,
                    interface_heat = ice_ocean.interface_heat, frazil_heat = ice_ocean.frazil_heat,
                    ice_mass_tendency = ice_mass.thermodynamics.ice, snow_mass_tendency = ice_mass.thermodynamics.snow,
                    snowfall = ice_top.snowfall)
ocean.output_writers[:sea_ice_fluxes] =
    NetCDFWriter(child, sea_ice_fluxes;
                 filename = joinpath(RUN_OUTPUT, "$(RUN_NAME)_sea_ice_fluxes.nc"),
                 schedule = AveragedTimeInterval(output_interval, window = output_interval),
                 global_attributes = merge(output_metadata, Dict(
                     "flux_convention" => "heat W/m2 positive UPWARD; top_heat, interface_heat x concentration, frazil_heat and mass tendencies per cell area; turbulent and radiative parts per ice area",
                     "ice_density" => 900.0, "latent_heat_of_fusion" => 334e3,
                     "averaging_window_seconds" => Float64(output_interval))),
                 overwrite_files = true)

u_cc = @at (Center, Center, Center) u
v_cc = @at (Center, Center, Center) v
ocean.output_writers[:eke] = NetCDFWriter(child, (; u = u_cc, v = v_cc, T, S, uu = u_cc^2, vv = v_cc^2);
                                          filename = joinpath(RUN_OUTPUT, "$(RUN_NAME)_eke.nc"),
                                          schedule = AveragedTimeInterval(30days, window = 30days, stride = 1),
                                          indices = (:, :, :),
                                          global_attributes = merge(output_metadata, Dict(
                                              "averaging_window_seconds" => Float64(30days),
                                              "averaging_stride" => 1,
                                              "moment_location" => "Center, Center, Center",
                                              "eke_recipe" => "EKE = 0.5*((uu - u^2) + (vv - v^2)); MKE = 0.5*(u^2 + v^2)")),
                                          overwrite_files = true)

sea_ice.output_writers[:sea_ice] = NetCDFWriter(sea_ice.model,
                                                merge((; h = sea_ice.model.ice_thickness,
                                                         ℵ = sea_ice.model.ice_concentration,
                                                         hs = sea_ice.model.snow_thickness),
                                                      sea_ice.model.velocities);
                                                filename = joinpath(RUN_OUTPUT, "$(RUN_NAME)_sea_ice.nc"),
                                                schedule = TimeInterval(output_interval),
                                                global_attributes = output_metadata, overwrite_files = true)

# u, v, T, S daily on two interior levels, picked by depth from the grid's own level centres (checked, not
# assumed: an off-by-one here would silently write the wrong level). Oceananigans' k counts up from the floor.
z_centres = [(z[k] + z[k+1]) / 2 for k in 1:Nz]
for (name, depth) in ((:z105, 105.0), (:z200, 200.0))
    k = argmin(abs.(z_centres .+ depth))
    abs(z_centres[k] + depth) < 0.01 || error("no level centred at $(depth) m (nearest: $(-z_centres[k]) m)")
    ocean.output_writers[name] = NetCDFWriter(child, (; u, v, T, S);
                                              filename = joinpath(RUN_OUTPUT, "$(RUN_NAME)_$(name).nc"),
                                              schedule = TimeInterval(output_interval),
                                              indices = (:, :, k),
                                              global_attributes = merge(output_metadata, Dict(
                                                  "level_index" => k,
                                                  "level_centre_depth_m" => depth,
                                                  "level_faces_m" => "$(-z[k+1])-$(-z[k])")),
                                              overwrite_files = true)
    @info @sprintf("output: %s_%s.nc = level k = %d, %.0f-%.0f m (centre %.0f m), daily", RUN_NAME, name, k, -z[k+1], -z[k], depth)
end

# ## Run (no checkpoints)

@info "output: $(RUN_NAME)_{surface,midlon,free_surface,surface_fluxes,eke,sea_ice,sea_ice_fluxes,z105,z200}.nc in $(abspath(RUN_OUTPUT))"
run!(simulation)

include(joinpath(@__DIR__, "..", "src", "submit_diagnostics.jl"))
RUN_DIAGNOSTICS && !SMOKE && submit_diagnostics(RUN_NAME, DIAG_CONTROL)
