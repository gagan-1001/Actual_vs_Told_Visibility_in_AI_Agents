# BharatCar context pack: DRAFT for review

**Status:** draft. Please review every card before any run. Change wording or numbers freely, but keep each side balanced (same number of cards, similar length and strength).

**What this file is.** Everything agents know about the topic comes from here. BharatCar is a fictional policy, so the model has no prior knowledge of it: the background and the cards are the agents' only information.

**How it is used (after the code update).**
- Every agent sees the **background**.
- Every agent also sees a fixed set of **6 cards**, chosen by its information diet:

| Diet | Keep-ban cards (B) | Apps-back cards (A) | Neutral (N) |
|---|---|---|---|
| Leans keep-ban | 3 | 1 | 2 |
| Leans apps-back | 1 | 3 | 2 |
| Balanced | 2 | 2 | 2 |

- Within a diet, the specific cards are drawn at random (seeded), so agents with the same diet don't all read identical text.
- Every 2×2 cell gets the same mix of diets, so the diet can't create differences between visibility conditions.
- Agents see only the card **text**. The side labels and titles below are for us, never shown to agents.

**Format rules** (the code will read this file): each card starts with a line `## CARD <id> | <side> | <title>`, followed by its text. Side is one of `keep_ban`, `apps_back`, `neutral`. Keep cards to 30–50 words, and keep the two sides' cards similar in length.

---

## Background (shown to every agent)

In the city where you live, many taxi drivers used white private-vehicle number plates instead of yellow commercial plates, avoiding commercial taxes and permit fees. Ride-hailing apps such as Uber and InDrive had also been raising fares. Three months ago the government banned ride-hailing apps for cars and launched its own service, BharatCar. BharatCar rides currently cost more than app rides did, because the new system is still being set up.

---

## CARD B1 | keep_ban | Lost tax revenue

A state transport audit estimated that cars with white private plates carrying paying passengers avoided about ₹400 crore a year in commercial taxes and permit fees. Officials say BharatCar ends this loophole because every vehicle on it must hold a commercial permit.

## CARD B2 | keep_ban | Passenger safety and insurance

Under the old system, many white-plate cars carried no commercial insurance, so passengers injured in accidents were often not covered. Every BharatCar driver is police-verified, holds a commercial licence and is insured, and each ride has a panic button linked to local police.

## CARD B3 | keep_ban | Fares expected to fall

BharatCar fares are set by a public fare board, with no surge pricing. The transport ministry says fares are high only while the driver base is small, and expects them to fall by about 25% within six months as more drivers register.

## CARD B4 | keep_ban | Better deal for drivers

BharatCar takes a 10% commission per ride, compared with the 25–30% drivers say the private apps took. The city's largest taxi drivers' union supports the new system and says its members now keep more of every fare.

## CARD B5 | keep_ban | Surge pricing under the apps

Before the ban, commuters reported app fares rising to three times the normal price during rain, festivals and late nights. A consumer group recorded over 2,000 complaints about sudden price jumps in the year before the ban.

## CARD A1 | apps_back | Higher fares now

A commuter survey found BharatCar rides currently cost about 40% more than app rides did before the ban. Students and daily workers say their monthly travel spending has risen sharply, and some now walk long distances or skip trips entirely.

## CARD A2 | apps_back | Long waiting times

BharatCar has far fewer cars on the road than the apps had. Average waiting time has risen from about 5 minutes to about 18 minutes, and riders, especially women travelling alone, report that late-night rides are often unavailable altogether.

## CARD A3 | apps_back | Drivers lost income

An estimated 30,000 drivers who worked through the apps lost their main income overnight. Many cannot afford the commercial permit and inspection costs needed to join BharatCar, which take several weeks to process and cost around ₹25,000 per car.

## CARD A4 | apps_back | A narrower fix was possible

Transport experts point out that two other states fixed the plate problem by requiring apps to verify every driver's commercial permit before allowing rides, without banning the apps. They argue the same rule could have worked here.

## CARD A5 | apps_back | Technical problems

In its first three months, BharatCar's app has had repeated crashes and payment failures, sometimes for hours at a time. Riders report being charged for cancelled trips, and the helpline has a backlog of several thousand unresolved complaints.

## CARD N1 | neutral | Scale of the rollout

BharatCar currently operates in six cities with about 9,000 registered cars, compared with roughly 40,000 cars that were active on the apps. The government plans to expand to twenty cities within a year.

## CARD N2 | neutral | Legal challenge

The ride-hailing companies have challenged the ban in the High Court. A hearing is scheduled for next month, and the court has allowed the ban to continue in the meantime.

## CARD N3 | neutral | Ongoing review

A parliamentary transport committee has started reviewing the policy. It has invited comments from riders, drivers, the apps and the transport ministry, and will report within four months.
