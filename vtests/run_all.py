## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
import subprocess
import sys
import time

from pathlib import Path

## personal
from huginn import manage_log

##
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    ## find all validation tests
    validation_root = Path(__file__).parent
    test_scripts = sorted(
        validation_root.rglob(
            "test_*.py",
        ),
    )
    if not test_scripts:
        manage_log.log_outcome(
            "no validation tests found",
            status=manage_log.OutcomeStatus.SKIPPED,
        )
        sys.exit(0)
    ## run each test as a subprocess and collect results
    results: list[tuple[str, bool, float]] = []
    for script_path in test_scripts:
        test_label = str(
            script_path.relative_to(
                validation_root,
            ),
        )
        manage_log.log_task(
            f"running {test_label}",
            prepend_empty_line=True,
        )
        start_time = time.perf_counter()
        test = subprocess.run(
            args=[sys.executable, str(script_path)],
            capture_output=True,
            text=True,
        )
        elapsed_time = time.perf_counter() - start_time
        test_passed = test.returncode == 0
        results.append((test_label, test_passed, elapsed_time))
        if test_passed:
            manage_log.log_outcome(
                f"{test_label} passed",
                status=manage_log.OutcomeStatus.SUCCESS,
                items={"elapsed": f"{elapsed_time:.2f}s"},
            )
        else:
            test_output = (test.stdout + test.stderr).strip()
            if test_output == "":
                test_output = "(no test output)"
            manage_log.log_outcome(
                f"{test_label} failed",
                status=manage_log.OutcomeStatus.FAILURE,
                items={
                    "elapsed": f"{elapsed_time:.2f}s",
                    "test_output": test_output[:500],
                },
            )
    ## print summary and exit with non-zero code if any test failed
    num_tests_passed = sum(1 for (_, _test_passed, _) in results if _test_passed)
    total_tests = len(results)
    total_elapsed_time = sum(_elapsed_time for (_, _, _elapsed_time) in results)
    result_by_test: dict[str, str] = {}
    for (test_label, test_passed, elapsed_time) in results:
        if test_passed:
            result_by_test[test_label] = f"pass ({elapsed_time:.2f}s)"
        else:
            result_by_test[test_label] = f"FAIL ({elapsed_time:.2f}s)"
    manage_log.log_note(
        f"{num_tests_passed}/{total_tests} validation tests passed in {total_elapsed_time:.2f}s.",
        items=result_by_test,
        prepend_empty_line=True,
    )
    if num_tests_passed < total_tests:
        sys.exit(1)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
