# 3D Ising solver replay at Λ = 11

These are two **independent** 785-bit reference calls with different settings.
The stepped case records step 2 (147 cumulative iterations) and the BFGS inputs to step 3.
The optimal case records step 157 (679 cumulative iterations), including the raw solver output.

The receipts preserve the numerical state, stopping criteria and printed solver results.
The launcher paths, site labels, memory request and job numbers 1 and 2 are placeholders.
Execution timestamps and unrelated storage and performance metadata have been removed.
Model labels and input identities correspond to the portable fixture cards.
The reconstructed ordered lists in `new_sdp_dirs.nsv` use one NUL after each
of the three paths for `deltaSig`, `deltaEps` and `theta`.
The reconstructed `call.json` metadata uses exit code zero as implied by the successful
receipt writer. These fixtures support offline parser and dispatch tests only.

Run `PYTHONPATH=src python3 -B -m unittest discover -s tests -p 'test_solver*.py' -v`.
The stepped case replays the archived receipt and checks the step, gradient and Hessian
against the next command. The optimal case exercises the raw output reader and checks
that the CPU adapter and the replay adapter agree with a simulated launch.
