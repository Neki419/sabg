import sys

if __name__ == "__main__":
    if "--legacy" in sys.argv:
        from sabg_old.app import main
    else:
        from sabg.gui.app import main

    sys.exit(main())
