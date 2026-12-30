# Sales Motion Advisor 2

## Which deal would you support?

When I was a data scientist supporting technical sales, part of my job was looking at the activities we did throughout a sales cycle. I was interested in when it made sense to run a workshop, put together a custom demo or invest the time in a proof of concept.

That led me to a question I wanted to explore for this hackathon. If two sellers ask for the same solution architect and I can only support one of them, how do I decide where that person’s time will make the biggest difference?

## What I built

I built Sales Motion Advisor 2 in IBM watsonx Orchestrate. A seller uploads a synthetic CSV, and the agent identifies the opportunities that are missing outcomes. With the seller’s permission, it uses hosted TabPFN to estimate the probability of winning each open deal within 90 days.

I wanted the seller to be able to push back on the recommendation. If I tell you a custom demo costs the same as a technical review, you’re probably going to question that. You can change either cost in the same conversation and see whether you’d still make the same call.

The agent passes those assumptions to a Python service that calculates incremental profit, checks whether the proposed changes are possible and compares both assignments with leaving the architect available. It can also show how much each deal’s win probability would have to improve just to cover the cost.

## What changed my decision

In my demo, TabPFN uses 100 labelled examples to score two deals. The $410,000 opportunity comes back at 91.74%. The $215,000 opportunity comes back at 5.59%.

If the architect costs $10,000 and adds five percentage points to either deal, I’d support the larger one. At a 60% contribution margin, that gives me $2,300 in expected incremental profit.

Now suppose the first customer only needs a final technical review, while the second wants to see a working demo before they move forward. I change the assumed impact to one percentage point for the review and 15 for the demo. The review now loses $7,540 and the demo adds $9,350.

That’s a **$16,890 difference between the two assignments**. Compared with leaving the architect available, the demo adds **$9,350**.

Then I change the cost of the review to $2,000 and the demo to $20,000. I’d go back to the first opportunity, but the expected benefit is down to $460. At that point, I’d want to know how confident the seller is that the review will help.

## What I’d test next

I used synthetic data and supplied the assumptions about how much the architect could improve each deal’s chances. The forecasts stayed the same throughout. The dollar amounts show how sensitive the decision is to those assumptions.

In a pilot, I’d start with comparable opportunities where there’s genuine uncertainty about whether to involve an architect. I’d track the time spent, delivery costs and outcomes over 90 days to see whether the extra contribution justified the investment.

I built this project independently. It uses no customer data or proprietary employer code and carries no endorsement from IBM or Prior Labs.
