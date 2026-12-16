import sys

if len(sys.argv) > 1 and sys.argv[1] == "report":   # read-only, needs no Alpaca keys
    from .report import main as report_main
    report_main(sys.argv[2:])
else:
    from .screener import main
    main()
