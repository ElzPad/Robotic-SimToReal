import argparse
import optuna

from training_hopper.train_noDR import Config, train, evaluate

def make_objective(timesteps):
    def objective(trial):
        # Sample hyperparameters
        learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True)
        batch_size = trial.suggest_categorical("batch_size", [64, 128, 256])
        n_epochs = trial.suggest_int("n_epochs", 5, 20)
        # PPO-specific parameters (categorical, standard values)
        gamma = trial.suggest_categorical("gamma", [0.97, 0.98, 0.99, 0.995, 0.999])
        gae_lambda = trial.suggest_categorical("gae_lambda", [0.90, 0.95, 0.98, 1.0])
        clip_range = trial.suggest_categorical("clip_range", [0.1, 0.2, 0.3])
        

        # Optional: name this run
        trial_name = f"lr{learning_rate:.0e}_bs{batch_size}_ep{n_epochs}_g{gamma}_gae{gae_lambda}_clip{clip_range}"

        cfg = Config(
            dr_mode="no_dr",
            total_timesteps=timesteps,
            learning_rate=learning_rate,
            batch_size=batch_size,
            n_epochs=n_epochs,
            log_dir=f"results/optuna/no_dr/{trial_name}",
            model_name="optuna_ppo",
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range
        )

        print(f"\n🔧 Trial: {trial_name}")
        model = train(cfg)
        avg_return_source = evaluate(model, "CustomHopper-source-v0", n_episodes=20)
        avg_return_target = evaluate(model, "CustomHopper-target-v0", n_episodes=20)

        with open(f"results/optuna/no_dr/00_evaluation.md", "a") as f:
            print(f"- results/optuna/no_dr/{trial_name}/optuna_ppo.zip (steps: {timesteps})\n"
                f"\t- Evaluation on CustomHopper-source-v0 - Avg return: {avg_return_source:.2f}\n"
                f"\t- Evaluation on CustomHopper-target-v0 - Avg return: {avg_return_target:.2f}",
                file=f
            )

        # Maximize return → minimize negative return
        return -avg_return_target
    return objective

def make_udr_objective(timesteps, fixed_lr, fixed_batch_size, fixed_n_epochs):
    def objective(trial):
        # Sample UDR mass bounds for each part
        lb_thigh = trial.suggest_float("lb_thigh", 0.6, 1.0, step=0.05)
        ub_thigh = trial.suggest_float("ub_thigh", 1.0, 1.4, step=0.05)
        lb_leg = trial.suggest_float("lb_leg", 0.6, 1.0, step=0.05)
        ub_leg = trial.suggest_float("ub_leg", 1.0, 1.4, step=0.05)
        lb_foot = trial.suggest_float("lb_foot", 0.6, 1.0, step=0.05)
        ub_foot = trial.suggest_float("ub_foot", 1.0, 1.4, step=0.05)

        trial_name = f"udr_lb{lb_thigh:.2f}_{lb_leg:.2f}_{lb_foot:.2f}_ub{ub_thigh:.2f}_{ub_leg:.2f}_{ub_foot:.2f}"
        cfg = Config(
            dr_mode="udr",
            total_timesteps=timesteps,
            learning_rate=fixed_lr,
            batch_size=fixed_batch_size,
            n_epochs=fixed_n_epochs,
            log_dir=f"results/optuna/udr/{trial_name}",
            model_name="optuna_ppo",
            uniform_dr_mass_bounds={
                "thigh": (lb_thigh, ub_thigh),
                "leg": (lb_leg, ub_leg),
                "foot": (lb_foot, ub_foot),
            },
        )
        print(f"\n🔧 UDR Trial: {trial_name}")
        model = train(cfg)
        avg_return_source = evaluate(model, "CustomHopper-source-v0", n_episodes=20)
        avg_return_target = evaluate(model, "CustomHopper-target-v0", n_episodes=20)

        with open(f"results/optuna/udr/00_evaluation.md", "a") as f:
            print(f"- results/optuna/udr/{trial_name}/optuna_ppo.zip (steps: {timesteps})\n"
                f"\t- Evaluation on CustomHopper-source-v0 - Avg return: {avg_return_source:.2f}\n"
                f"\t- Evaluation on CustomHopper-target-v0 - Avg return: {avg_return_target:.2f}",
                file=f
            )

        return -avg_return_target
    return objective

def make_adr_objective(timesteps, fixed_lr, fixed_batch_size, fixed_n_epochs):
    def objective(trial):
        expansion_rate = trial.suggest_float("expansion_rate", 0.02, 0.2, step=0.01)
        expand_every = trial.suggest_int("expand_every", 5, 30)
        threshold_up = trial.suggest_float("threshold_up", 1000.0, 2000.0, step=50)
        threshold_down = trial.suggest_float("threshold_down", 0.0, 500.0, step=50)

        trial_name = f"adr_er{expansion_rate:.3f}_ee{expand_every}_tu{threshold_up:.0f}_td{threshold_down:.0f}"
        cfg = Config(
            dr_mode="autodr",
            total_timesteps=timesteps,
            learning_rate=fixed_lr,
            batch_size=fixed_batch_size,
            n_epochs=fixed_n_epochs,
            log_dir=f"results/optuna/adr/{trial_name}",
            model_name="optuna_ppo",
            auto_dr_expansion_rate=expansion_rate,
            auto_dr_expand_every=expand_every,
            auto_dr_threshold_up=threshold_up,
            auto_dr_threshold_down=threshold_down,
        )
        print(f"\n🔧 ADR Trial: {trial_name}")
        model = train(cfg)
        avg_return_source = evaluate(model, "CustomHopper-source-v0", n_episodes=20)
        avg_return_target = evaluate(model, "CustomHopper-target-v0", n_episodes=20)

        with open(f"results/optuna/adr/00_evaluation.md", "a") as f:
            print(f"- results/optuna/adr/{trial_name}/optuna_ppo.zip (steps: {timesteps})\n"
                f"\t- Evaluation on CustomHopper-source-v0 - Avg return: {avg_return_source:.2f}\n"
                f"\t- Evaluation on CustomHopper-target-v0 - Avg return: {avg_return_target:.2f}",
                file=f
            )

        return -avg_return_target
    return objective

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dr_mode", type=str, default="no_dr", choices=["no_dr", "udr", "autodr"])
    parser.add_argument("--n_trials", type=int, default=10)
    parser.add_argument("--timesteps", type=int, default=500_000)
    args = parser.parse_args()

    match args.dr_mode:
        case "no_dr":
            print("SELECTED: no domain randomization.\n")
            objective = make_objective(args.timesteps)
        case "udr":
            print("SELECTED: uniform domain randomization.\n")
            objective = make_udr_objective(args.timesteps, 4e-4, 128, 16)
        case "autodr":
            print("SELECTED: automatic domain randomization.\n")
            objective = make_adr_objective(args.timesteps, 4e-4, 128, 16)
        case _:
            print("Invalid input for dr_mode cli argument.\nQuitting...")
            return -1

    study = optuna.create_study(direction="minimize", study_name=f"ppo_{args.dr_mode}_study")
    study.optimize(objective, n_trials=args.n_trials)

    print("✅ Best trial:")
    print(study.best_trial.params)

if __name__ == "__main__":
    main()