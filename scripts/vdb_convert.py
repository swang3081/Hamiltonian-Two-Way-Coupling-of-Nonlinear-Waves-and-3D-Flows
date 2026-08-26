import os
import glob

import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("d", type=str)
    args = parser.parse_args()

    root_dir = os.path.join(args.d, "volume")
    if not os.path.exists(root_dir):
        print(f"Directory {root_dir} does not exist.")
    else:
        files = glob.glob(os.path.join(root_dir, "**", "*.nvdb"), recursive=True)
        for file in files:
            print(f"Converting {file}")
            os.system(
                f".\\thirdparty\\VDBTool\\bin\\vdbtool.exe -f {file} {file.replace('.nvdb', '.vdb')}"
            )
            os.remove(file)
