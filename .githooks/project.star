# Rules for the demos, each for a mistake that once got in.

CODE = ["*.c99", "*.c23", "*.cpp", "*.f90", "*.go", "*.js", "*.py", "*.rs"]

check("min_and_max_bracketed", paths = ["*.c99", "*.c23", "*.cpp"], view = "raw",
      patterns = {"call": r"(^|[^(])std::(ranges::)?(min|max)\(|\((std::(ranges::)?(min|max))\([^)]|>::(min|max)\(\)", "include": r"^\s*#\s*include"},
      unless = ["include"],
      message = "{path} calls min or max, which <windows.h> defines as macros; write (std::min)(a, b):")
example(rejects = "min_and_max_bracketed", path = "chess/probe.cpp", text = "int least = std::min(1, 2);\n")
example(accepts = "min_and_max_bracketed", path = "chess/probe.cpp", text = "int least = (std::min)(1, 2);\n")

check("sources_name_no_build_folder", paths = CODE, view = "raw",
      patterns = {"folder": r"[\"'](\./)?build[a-z_]*/"},
      message = "{path} names a build folder, which only commands may do; let CMake put the files side by side:")
example(rejects = "sources_name_no_build_folder", path = "quotes/probe.js", text = "import create from \"./build_release/quotes.js\";\n")
example(accepts = "sources_name_no_build_folder", path = "quotes/probe.js", text = "import create from \"./quotes.mjs\";\n")

check("build_folders_say_their_kind", paths = CODE + ["*.md"], view = "raw",
      patterns = {"plain": r"(-B|--build) build( |$)|(^|[\s`])build/"},
      message = "{path} calls a build folder just build; name its kind, such as build_release:")
example(rejects = "build_folders_say_their_kind", path = "chess/README.md", text = "cmake -B build\n")
example(accepts = "build_folders_say_their_kind", path = "chess/README.md", text = "cmake -B build_release\n")

check("readmes_leave_out_noise", paths = ["*.md"], view = "raw",
      patterns = {"noise": r"(?i)\bbusy\b|medians? of [a-z0-9]+ .*(rounds|runs)|single runs"},
      message = "{path} describes how noisy a measurement was; name the machine, threads and sizes instead:")
example(rejects = "readmes_leave_out_noise", path = "chess/README.md", text = "> Medians of three rounds on a busy Mac.\n")
example(accepts = "readmes_leave_out_noise", path = "chess/README.md", text = "> On 18 threads of an Apple M5 Pro.\n")

check("no_throwaway_copies", paths = ["*.cpp", "*.py", "*.rs"], view = "raw",
      patterns = {"copy": r"as_(mut_)?slice\(\)\[|\*\s*sz::split\(.*\.begin\(\)|np\.(array|stack)\(list\("},
      message = "{path} builds a temporary only to index or copy it; ask the library for the row or stream it:")
example(rejects = "no_throwaway_copies", path = "stocks/probe.rs", text = "check(&prices.as_slice()[row]);\n")
example(accepts = "no_throwaway_copies", path = "stocks/probe.rs", text = "prices.row(row).is_some_and(check);\n")
