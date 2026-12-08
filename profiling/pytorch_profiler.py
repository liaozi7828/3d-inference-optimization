from benchmarks.inference_benchmark import arguments, run


args = arguments()
args.repeats = 1
run(args, profile=True)
