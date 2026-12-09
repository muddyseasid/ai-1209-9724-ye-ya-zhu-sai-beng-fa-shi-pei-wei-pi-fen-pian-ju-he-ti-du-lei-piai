.PHONY: test demo bench fuzz serve

test:
	PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=src python3 -m piston_pump_rank.cli demo

bench:
	PYTHONPATH=src python3 -m piston_pump_rank.cli bench --items 1500 --batch-size 50

fuzz:
	PYTHONPATH=src python3 -m piston_pump_rank.cli fault-replay

serve:
	PYTHONPATH=src python3 -m piston_pump_rank.cli serve --host 0.0.0.0 --port 8000
