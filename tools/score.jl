# score.jl -- one machine-readable line per scorecard metric, collected by tools/run_diagnostics.jl:
#     SCORE <run> <roadmap row> <key> <value>
# A tool includes this and calls score(RUN, "1.1", "PF_vs_BSOSE", x) next to the number it already prints.
score(run, row, key, v) = println("SCORE ", run, " ", row, " ", key, " ",
                                  (v isa Real && isfinite(v)) ? round(Float64(v); sigdigits = 4) : "NaN")
