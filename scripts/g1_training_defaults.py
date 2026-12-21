"""Current G1 scratch-navigation defaults, resolved before Isaac starts."""

CURRENT_TERRAIN = "room_avoidance_simple7"
CURRENT_TASK = "Isaac-Nav-PPO-G1-v0"


def apply_g1_training_defaults(args, project_root=None):
    """Prepare random NAV initialization with a separately frozen flat controller.

    Historical terrains retain their explicit initialization choices. The current
    flat controller is checked against its pinned export before launching Isaac.
    """
    if args.terrain is None:
        args.terrain = CURRENT_TERRAIN if args.task == CURRENT_TASK else "legacy"
    simple7 = args.terrain == CURRENT_TERRAIN
    if args.g1_locomotion is None:
        args.g1_locomotion = "dd_gait" if simple7 else "legacy"
    if not simple7:
        if getattr(args, "simple7_relaxed", False):
            raise ValueError("--simple7_relaxed requires --terrain room_avoidance_simple7")
        return args
    if args.g1_locomotion == "flat":
        args.g1_locomotion = "dd_gait"
    if args.g1_locomotion != "dd_gait" or args.loco_latent != "off":
        raise ValueError("Current simple7 requires frozen DD gait and --loco_latent off.")
    if not getattr(args, "preflight_only", False):
        if args.max_iterations is None:
            raise ValueError("Specify --max_iterations explicitly for each training run (for example --max_iterations 3000).")
        if isinstance(args.max_iterations, bool) or not isinstance(args.max_iterations, int) or args.max_iterations <= 0:
            raise ValueError("--max_iterations must be a positive integer.")
    if args.from_scratch and (args.checkpoint or args.resume or args.load_run
                              or args.transfer_without_loco_latent or args.load_model_only):
        raise ValueError("--from_scratch cannot be combined with checkpoint/resume/transfer options.")
    if getattr(args, "simple7_relaxed", False):
        if args.from_scratch:
            run_name = "simple7_relaxed_scratch"
        else:
            if not args.checkpoint or args.resume or args.load_run or args.transfer_without_loco_latent:
                raise ValueError("Relaxed simple7 requires --from_scratch or an explicit model-only checkpoint.")
            args.load_model_only = True
            run_name = "simple7_relaxed_from9999_2573"
        args.enable_cameras = True
        for name, value in dict(num_envs=2048, save_interval=100, seed=60, run_name=run_name).items():
            if getattr(args, name) is None:
                setattr(args, name, value)
        return args
    resume_requested = bool(args.checkpoint or args.resume or args.load_run)
    if resume_requested:
        if args.load_model_only or args.transfer_without_loco_latent:
            conflicts = []
            if args.load_model_only:
                conflicts.append("load_model_only")
            if args.transfer_without_loco_latent:
                conflicts.append("transfer_without_loco_latent")
            raise ValueError(
                "Current simple7 checkpoint continuation cannot use "
                + ", ".join(conflicts)
                + "; omit those options to resume the optimizer and iteration."
            )
        args.enable_cameras = True
        for name, value in dict(num_envs=2048, save_interval=100, seed=60,
                                run_name="simple7_resume_2573").items():
            if getattr(args, name) is None:
                setattr(args, name, value)
        return args
    args.from_scratch = True
    args.enable_cameras = True
    for name, value in dict(num_envs=2048, save_interval=100,
                            seed=60, run_name="simple7_flat_scratch_2573").items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    # Explicit CLI values override the requested scratch-training defaults.
    # The SRU runner owns learning_rate/min_learning_rate defaults.
    return args
