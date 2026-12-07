# runs the whole project in order: prepare -> eda -> clustering
# run:  python src/run_all.py   (or run_all.sh / run_all.bat)

import prepare_data
import eda
import clustering

if __name__ == "__main__":
    print("=== 1. preparing data ===")
    prepare_data.main()
    print("\n=== 2. eda ===")
    eda.main()
    print("\n=== 3. clustering ===")
    clustering.main()
