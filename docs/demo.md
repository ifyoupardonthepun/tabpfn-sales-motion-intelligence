# Sales Motion Advisor 2 · Three-minute demo
Use one fresh chat throughout. Have the synthetic CSV ready and check API health, your connection and hosted credits. Only prompt 2 authorises hosted inference. Paste prompts silently and narrate while results load. Trim any pauses while the tools run. The figures below use the recorded scores.

## 0:00–0:20 · One architect, two deals

*Open a fresh Sales Motion Advisor 2 draft chat. Keep the CSV ready.*

**Say**

So when I was supporting technical sales, one of the things I worked on was figuring out when it made sense to do a workshop, a demo or a proof of concept. I wanted to take that a step further.

## 0:20–0:46 · Inspect the pipeline

*Paste prompt 1 and select advisor2_sales.csv in the picker. Point to rows 101 and 102.*

**Prompt 1**

```text
Inspect my synthetic sales CSV. Show the row count, the available outcomes and the rows that need predictions. Do not run inference yet.
```

**Say**

Let’s say I have two sellers asking for the same solution architect this week. I can only support one of them. How do I decide? I’ll start by uploading a synthetic CSV into Sales Motion Advisor 2, which I built in watsonx Orchestrate.

## 0:46–1:17 · Get the win forecasts

*Paste prompt 2. Hold on the returned scores. Use the actual numbers if they differ.*

**Prompt 2**

```text
I authorise hosted TabPFN inference on this synthetic CSV for won_within_90d only. Show the 90-day win probability for each unlabelled row.
```

**Say**

I have a hundred opportunities where I know the outcome and two where I don’t. I’m giving the agent permission to use TabPFN to estimate our chances of winning each deal in the next ninety days. The first one comes back at about ninety-two percent. The second is just under six.

## 1:17–1:50 · Compare equal effects

*Paste prompt 3. Highlight $2,300, −$3,550 and the $0 alternative.*

**Prompt 3**

```text
Use the CSV deal values, a 60% contribution margin and a $10,000 architect cost for either deal. Assume a 5 percentage point increase in win probability for each. Compare assigning one architect to row 101, row 102 or neither. Reuse saved forecasts.
```

**Say**

My initial reaction would be to go with the first deal. It’s worth almost twice as much and it’s more likely to close. So let’s see what happens if the architect costs ten thousand dollars and improves our chances by five percentage points on either deal. At a sixty percent margin, the first deal gives me twenty-three hundred dollars in incremental profit.

## 1:50–2:25 · Change only the assumed effect

*Paste prompt 4. Pause on the two profits. Leave the assignment gap visible.*

**Prompt 4**

```text
Keep all costs, CSV values and margin unchanged. Replace the assumed uplift with 1 percentage point for row 101 and 15 percentage points for row 102. Compare both assignments and neither. Show incremental profit and the gap between assignments. Do not rerun inference.
```

**Say**

Now, what if we were going to win that first deal anyway? Maybe all they need is a final review, whereas the second customer wants a demo built around their use case. Let’s assume the review adds one point and the demo adds fifteen. And now I’d go with the second deal. That’s a sixteen thousand eight hundred ninety dollar difference between the two assignments.

## 2:25–2:44 · Change only the cost

*Paste prompt 5. Point to the retained 1 pp and 15 pp, then the recommendation.*

**Prompt 5**

```text
Keep the same row-specific uplifts, CSV values and margin. Change only the architect cost to $2,000 for row 101 and $20,000 for row 102. Compare both assignments with leaving the architect unassigned. Reuse saved forecasts.
```

**Say**

But I’ve priced a custom demo the same as a review. So let’s make the review two thousand dollars and the demo twenty thousand. Now I’m back to the first deal, and I’m only ahead by four hundred sixty dollars.

## 2:44–3:00 · Close on the decision

*Cut to the architecture diagram or hold the final comparison. Stop at 3:00.*

**Say**

That’s what I wanted to get at. I only ran TabPFN once. What changed my decision was how much I thought we could help each customer and what it would cost.

## Recording notes

If the scores change, read them from the screen. Only use the scripted comparisons when the tested effects remain feasible. If hosted access fails, show a labelled offline replay with fixed scores, or use a prior recording. The $16,890 gap compares the two assignments. The gain versus doing nothing is $9,350. Neither figure is a measured result.
