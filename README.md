
## How to run the project
- Import the Daisee dataset from Kaggle
- Create a directory 'processed_dataset' in there you can create sub directories 'bored' 'not_bored'
- After creating virtual enivronment, import the requirements.txt packages
- To view the webcam run "python realtime_detection.py"

  ## Key things to look out for
  - Make sure your dataset splits in even quantity for any feature you use.
  - Incase the split is uneven try adding class weights, this can help with the class imbalance issue.
  - Also try shuffling your dataset so the model doesn't learn repetitive patterns.
