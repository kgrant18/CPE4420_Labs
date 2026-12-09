IT=120
L=4T_4pf
CMD="./sobel_optimized --prefetch 4 --threads 4 --iterations $IT --pool --kernel neon"

vcgencmd measure_temp 
vcgencmd get_throttled

$CMD > /dev/null

perf stat -r 5 -e cycles:u,instructions:u,cycles:k             -- $CMD > results/final_results/T2/${L}_cycles_instructions.txt 2>&1
#perf stat -r 5 -e cache-references:u,cache-misses:u            -- $CMD > results/${L}_cache.txt 2>&1
#perf stat -r 5 -e task-clock,context-switches,cpu-migrations,page-faults -- $CMD > results/final_results/${L}_os_activity.txt 2>&1

vcgencmd measure_temp
vcgencmd get_throttled

