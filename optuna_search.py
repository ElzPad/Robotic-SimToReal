import argparse
import optuna

from train_ppo import Config, train, evaluate

def make_objective(dr_mode):
    def objective(trial):
        # Sample hyperparameters
        learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True)
        batch_size = trial.suggest_categorical("batch_size", [64, 128, 256])
        n_epochs = trial.suggest_int("n_epochs", 5, 20)

        # Optional: name this run
        trial_name = f"lr{learning_rate:.0e}_bs{batch_size}_ep{n_epochs}"

        cfg = Config(
            dr_mode=dr_mode,
            learning_rate=learning_rate,
            batch_size=batch_size,
            n_epochs=n_epochs,
            log_dir=f"results/optuna/{trial_name}",
            model_name="optuna_ppo",
        )

        print(f"\n🔧 Trial: {trial_name}")
        model = train(cfg)
        avg_return = evaluate(model, "CustomHopper-source-v0", n_episodes=20)

        # Maximize return → minimize negative return
        return -avg_return
    return objective

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dr_mode", type=str, default="none", choices=["none", "udr", "autodr"])
    parser.add_argument("--n_trials", type=int, default=10)
    args = parser.parse_args()

    objective = make_objective(args.dr_mode)

    study = optuna.create_study(direction="minimize", study_name=f"ppo_{args.dr_mode}_study")
    study.optimize(objective, n_trials=args.n_trials)

    print("✅ Best trial:")
    print(study.best_trial.params)

if __name__ == "__main__":
    main()