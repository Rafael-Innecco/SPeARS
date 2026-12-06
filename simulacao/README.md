# SUMO Network simulation

Requirements: 
- Python
- SUMO simulator: https://eclipse.dev/sumo/; 
- SUMO_HOME must be set as an environment variable.

Folders `brasil-nove-julho` and `santo-amaro` contain the main SUMO configuration files for places in the city of São Paulo. Other folders may be used, but the files are unfinished, and results are not guaranteed.
You may also add your own scenarios to test SPeARS on.

The recommend way to run a simulation is using:

`python runner.py --folder <simulation-folder> --controller-config <controller YAML file --scenario <scenario (santo-amaro | brasil-nove-julho) --tod <(tarde | manha)`

The `ttl` argument still features in the code but is deprecated, and no longer impacts behavior.

The `extend-red` controller type yielded the best results, and is the most in-line with the phylosophy behind traffic control in São Paulo, but it may be worth considering all options depending on your use case.The `dummy` controller never extends any phase, and `always` extends every phase.
