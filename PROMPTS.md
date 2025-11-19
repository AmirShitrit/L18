# User Prompts

## Prompt 1
Generate an artificial (but intuitive) dataset with two independent variables (weight and height) and a response (dependent variable) of 0 or 1 where 0 conveys that the person is not obese and 1: the person IS obese. The sample side should be 1000 and should be read from a CSV file called samples.csv.

## Prompt 2
don't use external libs (no numpy nor pandas)

## Prompt 3
also, instead of defining the dataset in the csv file, just use a simple array of tuples in a separate samples.py file.

## Prompt 4
Append all of my last prompts to @PROMPTS.md

## Prompt 5
In a main.py file, import the samples file and plot the samples, along with a sigmoid function that best separates the samples between obese or not obese. Use Maximum Likelihood Estimates to find the best coefficients for the line (on which the sigmoid operates) that describes the prediction. Don't use sklearn, numpy or any other libraries other than math.

## Prompt 6
Re-plot the samples as a 3D log-likelihood function where height and weight are the x and z axes and the obese/not-obese (i.e. the response) is the y axis. then try to fit a sigmoid curve (not a line) using Maximum Likelyhood Estimates, log-loss function and Gradient Descent. Remove the 2D plot - not needed.

## Prompt 7
Take 50 random samples, and also plot their predicted response using different colors than the real data.

## Prompt 8
Generate 50 new samples (like in samples.py but in a test.py file) and plot them on the same chart. However, this time, don't generate the response, but rather try to predict it using the trained model.

## Prompt 9
generate a README.md file that explains what's going on here, including the theory, the samples, etc. Include the image you generated.

## Prompt 10
Add instructions to the README.md file, explaining how to run this program.
