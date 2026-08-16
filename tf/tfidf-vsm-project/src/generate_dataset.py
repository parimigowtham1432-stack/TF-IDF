import os
import random
import pandas as pd

def generate_dataset(output_path="data/news_dataset.csv", random_state=42):
    random.seed(random_state)

    categories = {
        "Technology": {
            "vocab": ["AI", "artificial intelligence", "machine learning", "software", "computer", "cloud", 
                      "cybersecurity", "robotics", "data", "processor", "algorithm", "technology"],
            "titles": [
                "Artificial Intelligence Advances in Data Science",
                "New Quantum Computer Processor Released",
                "Cybersecurity Threats Challenge Cloud Infrastructure",
                "Robotics Breakthrough Transforms Manufacturing",
                "Machine Learning Algorithms Optimize Software",
                "Cloud Computing Solutions Expand Enterprise Capabilities",
                "Tech Giants Unveil Next-Gen Processors",
                "Automated Data Analytics Boost System Efficiency",
                "Breakthrough in Artificial Intelligence and Neural Tech",
                "Cyber Security Experts Warn of Software Vulnerabilities",
                "Robotics Innovation Alters Future Workflows",
                "Advanced Software Solutions for Cloud Services"
            ],
            "templates": [
                "Artificial intelligence researchers developed a new system for analyzing large datasets and improving algorithm performance across cloud networks.",
                "Tech industry leaders announced a breakthrough in quantum computer processors, significantly increasing machine learning execution speed.",
                "A leading cybersecurity firm detected automated software vulnerabilities in public cloud storage systems, urging rapid technology updates.",
                "Robotics engineers revealed an advanced autonomous robot powered by smart algorithms to assist in modern industrial manufacturing.",
                "Researchers published findings on machine learning algorithms that enhance data privacy and cybersecurity in cloud computing platforms.",
                "Modern technology companies are investing heavily in computer architecture, next-generation processors, and cloud infrastructure.",
                "Artificial intelligence software is revolutionizing how data is processed, allowing algorithms to detect patterns efficiently.",
                "A cybersecurity conference highlighted new defense mechanisms against sophisticated computer network attacks and data breaches.",
                "Innovations in robotics and artificial intelligence have enabled smart machines to complete complex tasks autonomously.",
                "Cloud technology providers launched scalable processor systems designed specifically for intensive machine learning workloads."
            ]
        },
        "Sports": {
            "vocab": ["cricket", "football", "basketball", "tournament", "player", "team", "match", 
                      "championship", "coach", "score", "stadium", "sports"],
            "titles": [
                "Cricket Team Wins Thrilling Final Match",
                "Football Championship Reaches Final Tournament",
                "Basketball Legend Leads Team to Victory",
                "Head Coach Announces New Sports Strategy",
                "Stadium Packed for Championship Tournament",
                "Star Player Scores Record-Breaking Match Goal",
                "National Football Squad Secures Tournament Cup",
                "Cricket Captain Reflects on Team Performance",
                "Basketball League Prepares for Annual Championship",
                "Sports Fans Celebrate Stadium Victory",
                "Coach Praises Young Player After Stunning Score",
                "International Sports Tournament Kicks Off"
            ],
            "templates": [
                "The cricket team won the final match after an excellent performance in front of a packed stadium audience.",
                "In a thrilling football championship, the star player scored two crucial goals to secure tournament victory for his team.",
                "The head coach praised the basketball team for their tactical defense and high final score during the league match.",
                "Thousands of sports fans gathered at the national stadium to watch the championship match between top rival teams.",
                "The veteran cricket player announced his retirement following an outstanding match record in the international tournament.",
                "Football analysts discussed team strategies and player conditioning ahead of the upcoming world tournament championship.",
                "The basketball coach introduced young players into the starting lineup for the decisive tournament match.",
                "A dramatic final score led the cricket team to their first major championship title in over a decade.",
                "Sports commentators praised the player's agility and determination during the grueling championship football match.",
                "The stadium atmosphere was electric as the basketball team staged a late comeback to win the tournament match."
            ]
        },
        "Business": {
            "vocab": ["market", "company", "investment", "stock", "finance", "bank", "economy", 
                      "profit", "revenue", "business", "industry", "trade"],
            "titles": [
                "Stock Market Growth Surprises Global Investors",
                "Tech Company Reports Record Annual Revenue",
                "Central Bank Adjusts Interest Rates for Economy",
                "Investment Firm Expands Global Financial Services",
                "Industry Leaders Discuss Corporate Trade Policies",
                "Business Profits Soar Despite Economic Challenges",
                "Stock Price Rallies Following Quarterly Profit Report",
                "Major Bank Increases Financial Investment Portfolio",
                "Global Market Reacts to Changing Industry Trends",
                "Retail Company Expands Business Operations",
                "Finance Experts Predict Steady Economic Growth",
                "International Trade Agreement Boosts Corporate Revenue"
            ],
            "templates": [
                "The stock market increased as investors responded positively to economic reports and strong corporate profit figures.",
                "A leading tech company announced record quarterly revenue, driving up its stock price and boosting market confidence.",
                "The central bank lowered interest rates to stimulate finance and encourage business investment across key domestic industries.",
                "Financial analysts noted steady economic growth as multinational companies reported rising profits and expanded global trade.",
                "Investment firms are reallocating capital into green energy projects, expecting long-term revenue growth and market stability.",
                "Major retail companies reported strong profit margins despite ongoing supply chain disruptions in the global trade market.",
                "Commercial bank executives discussed new financial strategies to support small business growth and industry investment.",
                "Stock market indices surged today as positive corporate earnings reports reassured institutional investors worldwide.",
                "The international trade summit focused on boosting cross-border business investment and strengthening national economies.",
                "Company executives announced strategic business acquisitions designed to double market share and enterprise revenue."
            ]
        },
        "Politics": {
            "vocab": ["government", "minister", "election", "policy", "parliament", "political", 
                      "law", "campaign", "party", "voters", "public"],
            "titles": [
                "Government Announces New Public Service Policy",
                "Parliament Debates Major Economic Law Bill",
                "Prime Minister Launches New Election Campaign",
                "Political Parties Prepare for Upcoming Public Vote",
                "New Environmental Policy Passed in Parliament",
                "Voters Turn Out for Historic National Election",
                "Government Leaders Propose Healthcare Law Reforms",
                "Minister Outlines Key Political Campaign Objectives",
                "Parliamentary Committee Reviews Public Policy Proposal",
                "Election Officials Prepare for Upcoming Campaign Vote",
                "Political Leaders Address Public Concerns in Debate",
                "Government Enacts New Law to Support Local Communities"
            ],
            "templates": [
                "The government announced a new policy to improve public services, address economic concerns, and reform national law.",
                "Members of parliament held an intense debate regarding the proposed political legislation and election campaign funding.",
                "The prime minister addressed the public during an election campaign event, emphasizing key government policy achievements.",
                "Voters across the country prepared for the upcoming political election as candidates from all parties debated policy platforms.",
                "Parliament successfully passed landmark law reforms designed to enhance public accountability and strengthen democratic governance.",
                "Political analysts evaluated party campaign strategies and voter sentiment following the latest parliament debates.",
                "The cabinet minister introduced new legislative proposals to reform public infrastructure and government welfare programs.",
                "Voter turnout reached record levels in the national election as citizens cast ballots for competing political parties.",
                "Government officials released details of a comprehensive public health policy aimed at improving regional medical services.",
                "Parliamentary leaders reached a bipartisan agreement on the new law, marking a significant political victory for voters."
            ]
        },
        "Entertainment": {
            "vocab": ["movie", "film", "actor", "actress", "music", "concert", "director", 
                      "cinema", "series", "audience", "entertainment", "celebrity"],
            "titles": [
                "New Movie Released to Universal Critical Acclaim",
                "Famous Director Announces New Film Series",
                "Star Actor Wins Award at Annual Cinema Gala",
                "Music Legend Performs Live at Packed Concert",
                "Hit Streaming Series Captivates Global Audience",
                "Renowned Actress Stars in Highly Anticipated Film",
                "Cinema Industry Celebrates Breakthrough Movie Release",
                "Live Music Concert Draws Thousands of Excited Fans",
                "Celebrity Director Discusses Future Entertainment Projects",
                "Blockbuster Movie Breaks Box Office Cinema Records",
                "Popular Television Series Renewed for Another Season",
                "Musical Performance Receives Standing Ovation from Audience"
            ],
            "templates": [
                "The latest movie received positive reviews from audiences and critics, praising the lead actor and visionary director.",
                "Thousands of fans attended the outdoor music concert, enjoying performances by famous artists and celebrity guests.",
                "A prominent film director announced an ambitious new cinema series featuring award-winning actor and actress talents.",
                "The popular television streaming series returned for a new season, captivating a worldwide audience with dramatic twists.",
                "Celebrity news highlighted the glamorous premiere of the blockbuster film, which broke weekend box office cinema records.",
                "Music critics lauded the album's innovative sound, predicting major awards for the singer at upcoming entertainment events.",
                "The acclaimed actress delivered a powerful performance in the independent film, earning high praise from cinema reviewers.",
                "Movie theater owners reported record attendance as audiences flocked to see the year's biggest entertainment release.",
                "The renowned musical director organized a benefit concert featuring top performing artists from across the entertainment industry.",
                "An engaging plot and brilliant acting made the new film series an instant favorite among cinema enthusiasts globally."
            ]
        }
    }

    records = []
    doc_id = 1

    for cat_name, cat_data in categories.items():
        vocab = cat_data["vocab"]
        titles = cat_data["titles"]
        templates = cat_data["templates"]
        
        for i in range(60):
            # Select base template and title reproducibly
            title = titles[i % len(titles)]
            base_template = templates[i % len(templates)]
            
            # Select additional sentences from category template pool to build unique article
            extra_sentence = templates[(i + 3) % len(templates)]
            
            # Inject extra category terms to ensure rich vocabulary usage
            sample_words = random.sample(vocab, k=4)
            added_context = f" Key discussion highlighted {sample_words[0]} and {sample_words[1]}, with focus on {sample_words[2]} and {sample_words[3]}."
            
            full_text = f"{base_template} {extra_sentence}{added_context}"
            
            records.append({
                "ID": doc_id,
                "Title": f"{title} (Doc #{doc_id})",
                "Text": full_text,
                "Category": cat_name
            })
            doc_id += 1

    df = pd.DataFrame(records)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print("Dataset created successfully.")
    print(f"Total documents: {len(df)}")
    counts = df["Category"].value_counts()
    for cat in ["Technology", "Sports", "Business", "Politics", "Entertainment"]:
        print(f"{cat}: {counts.get(cat, 0)}")

if __name__ == "__main__":
    generate_dataset()
