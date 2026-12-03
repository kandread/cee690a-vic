# Build-time warm-up: open the lecture notebook headlessly so Pluto instantiates and
# precompiles its embedded environment, and report any cell that errors.
import Pluto

path = ARGS[1]
session = Pluto.ServerSession()
nb = Pluto.SessionActions.open(session, path; run_async=false)

errored = [c for c in nb.cells if c.errored]
println("Warm-up: ", length(nb.cells), " cells, ", length(errored), " errored")
for c in errored
    println("  ", c.cell_id, ": ", first(string(c.output.body), 300))
end
# End-to-end VIC check through the notebook's own objective (999 means VIC or I/O failed)
obj = Pluto.WorkspaceManager.eval_fetch_in_workspace((session, nb), :(vic_objective(θ_GUESS)))
println("vic_objective(θ_GUESS) = ", obj)

Pluto.SessionActions.shutdown(session, nb; async=false)
(isempty(errored) && obj isa Real && obj < 999) || exit(1)
