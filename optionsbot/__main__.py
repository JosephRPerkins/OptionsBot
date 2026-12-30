import sys

command = sys.argv[1] if len(sys.argv) > 1 else ""
if command == "report":       # read-only, needs no Alpaca keys
    from .report import main as report_main
    report_main(sys.argv[2:])
elif command == "backtest":   # read-only, keeps its own price history file
    from .backtest import main as backtest_main
    backtest_main(sys.argv[2:])
elif command == "compare":    # read-only, uses the history downloaded by backtest
    from .compare import main as compare_main
    compare_main(sys.argv[2:])
else:
    from .screener import main
    main()
