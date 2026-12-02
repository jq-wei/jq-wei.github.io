// get the ninja-keys element
const ninja = document.querySelector('ninja-keys');

// add the home and posts menu items
ninja.data = [{
    id: "nav-about",
    title: "about",
    section: "Navigation",
    handler: () => {
      window.location.href = "/";
    },
  },{id: "nav-blog",
          title: "blog",
          description: "",
          section: "Navigation",
          handler: () => {
            window.location.href = "/blog/";
          },
        },{id: "nav-cv",
          title: "cv",
          description: "",
          section: "Navigation",
          handler: () => {
            window.location.href = "/cv/";
          },
        },{id: "dropdown-bookshelf",
              title: "bookshelf",
              description: "",
              section: "Dropdown",
              handler: () => {
                window.location.href = "/books/";
              },
            },{id: "dropdown-blog",
              title: "blog",
              description: "",
              section: "Dropdown",
              handler: () => {
                window.location.href = "/blog/";
              },
            },{id: "post-ways-to-make-rl-training-data-without-people-writing-it",
        
          title: "Ways to make RL training data without people writing it?",
        
        description: "Post-training for LLM runs on tasks with verifiable solution, and often someone usually has to write those tasks.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/ways-to-make-rl-training-data-without-people-writing-it/";
          
        },
      },{id: "post-post-train-with-skyrl-build-model-and-basic-training-loop",
        
          title: "Post-train with SkyRL: Build Model and Basic Training Loop",
        
        description: "How SkyRL puts the policy, reference and critic models on N GPUs with Ray actor groups, and how the trainer reaches them through WorkerDispatch.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/skyrl-build-models-training-loop/";
          
        },
      },{id: "post-can-repeating-transformer-layers-help",
        
          title: "Can Repeating Transformer Layers Help?",
        
        description: "Repeating a block adds computation without adding another copy of its weights.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/can-repeating-transformer-layers-help/";
          
        },
      },{id: "post-recurrent-state-and-depth-two-new-llm-architectures",
        
          title: "Recurrent State and Depth: Two ‘new’ LLM Architectures",
        
        description: "Notes and hands-on experiments on recurrent-state hybrid attention and recurrent-depth looped Transformers.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/recurrent-state-and-depth/";
          
        },
      },{id: "post-tirx-gemm-detailed-technical-notes",
        
          title: "TIRx GEMM - Detailed Technical Notes",
        
        description: "Detailed technical notes for the nine-stage TIRx GEMM optimization journey on NVIDIA Blackwell.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/tirx-gemm-detailed-technical-notes/";
          
        },
      },{id: "post-python-syntax-ptx-level-control-a-gemm-at-98-of-cublas-on-blackwell",
        
          title: "Python Syntax, PTX-Level Control - A GEMM at 98% of cuBLAS on Blackwell...",
        
        description: "A nine-stage TIRx GEMM optimization journey on NVIDIA B200, reaching 97.9% of cuBLAS throughput.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/tirx-gemm-blackwell/";
          
        },
      },{id: "post-cuda-foundation",
        
          title: "CUDA foundation",
        
        description: "Notes on CUDA hardware, memory architecture, coalescing, shared memory, atomics, warps, streams, and error checking.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/cuda-foundation/";
          
        },
      },{id: "post-from-lunarlander-to-string-stable-platooning",
        
          title: "From LunarLander to String-Stable Platooning",
        
        description: "An LLM-guided handwritten controller suppresses string amplification under delay, noise, and heterogeneity; a tuned robust CACC baseline then clarifies the real boundary.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/platooning-string-stability-harness/";
          
        },
      },{id: "post-rl-fundamental-part-1",
        
          title: "RL fundamental-part 1",
        
        description: "Notes on reinforcement learning basics, policy gradients, PPO, DDPG, SAC, RLHF, and GRPO.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/rl-fundamental-part-1/";
          
        },
      },{id: "post-when-reward-chasing-meets-robustness",
        
          title: "When Reward Chasing Meets Robustness",
        
        description: "A follow-up LunarLander lab note: an LLM-guided handwritten controller reaches PPO-like reward, then exposes the tradeoff between nominal performance and robustness.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/lunar-lander-reward-robustness-gap/";
          
        },
      },{id: "post-heuristic-learning-for-control-building-a-harness-beyond-gradients",
        
          title: "Heuristic Learning for Control: Building a Harness Beyond Gradients",
        
        description: "Notes from building a small heuristic-learning control harness where an LLM reads experiment logs, edits non-neural controllers, tunes parameters, and refines failure modes without gradient training.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/heuristic-learning-control-harness/";
          
        },
      },{id: "post-kv-cache-management-quantization-and-compression",
        
          title: "KV Cache Management: Quantization and Compression",
        
        description: "A walk-through of representative KV cache compression (Scissorhands, Top-K attention, SnapKV, PyramidKV) and quantization (TurboQuant, RaBitQ) methods for long-context LLM inference.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/kv-cache-quantization-compression/";
          
        },
      },{id: "post-kimi-attention-residual-rethinking-layer-connections-in-transformers",
        
          title: "Kimi Attention Residual: Rethinking Layer Connections in Transformers",
        
        description: "A breakthrough in residual architecture that applies attention mechanisms across layers, not just tokens",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/kimi-attention-residual/";
          
        },
      },{id: "post-action-planning-and-memory-the-foundation-of-llm-agents",
        
          title: "Action, Planning, and Memory: The Foundation of LLM Agents",
        
        description: "Exploring three foundational frameworks for LLM agents - ReAct (action and reasoning), Tree of Thoughts (planning and search), and Reflexion (memory and learning) - that transform passive language models into capable autonomous agents.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/action-planning-memory-foundation-llm-agents/";
          
        },
      },{id: "post-mamba-linear-time-sequence-modeling-with-selective-state-spaces",
        
          title: "Mamba: Linear-Time Sequence Modeling with Selective State Spaces",
        
        description: "Notes on Mamba paper by Albert Gu and Tri Dao - exploring selective state space models as an alternative to transformers with fixed-size internal states and efficient inference.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/mamba-linear-time-sequence-modeling/";
          
        },
      },{id: "post-mhc-manifold-constrained-hyper-connections",
        
          title: "mHC: Manifold-Constrained Hyper-Connections",
        
        description: "Notes on DeepSeek&#39;s mHC paper - extending residual connections with Hyper-Connections constrained on double stochastic matrix manifolds for stability. Covers implementation with Sinkhorn-Knopp algorithm and performance improvements.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/mhc-manifold-constrained-hyper-connections/";
          
        },
      },{id: "post-react-synergizing-reasoning-and-acting-in-language-models",
        
          title: "ReAct: Synergizing Reasoning and Acting in Language Models",
        
        description: "Notes on ReAct - a paradigm for LLM agents that combines reasoning traces and task-specific actions. Covers prompt engineering, fine-tuning approaches, and implementation of zero-shot ReAct agents with LangChain.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/react-synergizing-reasoning-acting/";
          
        },
      },{id: "post-a-survey-on-in-context-learning",
        
          title: "A Survey on In-Context Learning",
        
        description: "Survey notes on in-context learning (ICL) - a paradigm for LLMs to learn tasks from few examples without parameter updates. Covers ICL mechanisms, prompt engineering, and comparison of causalLM vs prefixLM.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2025/in-context-learning-survey/";
          
        },
      },{id: "post-transformer-basics-architecture-and-data-flow",
        
          title: "Transformer Basics: Architecture and Data Flow",
        
        description: "Understanding the transformer architecture from model layers and token sequence perspectives",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2025/transformer-basics/";
          
        },
      },{id: "post-hipporag-neurobiologically-inspired-long-term-memory-for-llms",
        
          title: "HippoRAG: Neurobiologically Inspired Long-Term Memory for LLMs",
        
        description: "Paper reading notes on HippoRAG - using knowledge graphs and PageRank for better RAG retrieval",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2025/hipporag-paper-notes/";
          
        },
      },{id: "books-the-godfather",
          title: 'The Godfather',
          description: "",
          section: "Books",handler: () => {
              window.location.href = "/books/the_godfather/";
            },},{id: "news-main-topics-i-worked-on-in-hkrc-huawei",
          title: 'Main topics I worked on in HKRC Huawei',
          description: "",
          section: "News",handler: () => {
              window.location.href = "/news/announcement_2/";
            },},{id: "news-i-will-join-eqt-group-to-develop-ai-solutions-in-finance",
          title: 'I will join EQT group to develop AI solutions in Finance.',
          description: "",
          section: "News",},{id: "projects-project-1",
          title: 'project 1',
          description: "with background image",
          section: "Projects",handler: () => {
              window.location.href = "/projects/1_project/";
            },},{id: "projects-project-2",
          title: 'project 2',
          description: "a project with a background image and giscus comments",
          section: "Projects",handler: () => {
              window.location.href = "/projects/2_project/";
            },},{id: "projects-project-3-with-very-long-name",
          title: 'project 3 with very long name',
          description: "a project that redirects to another website",
          section: "Projects",handler: () => {
              window.location.href = "/projects/3_project/";
            },},{id: "projects-project-4",
          title: 'project 4',
          description: "another without an image",
          section: "Projects",handler: () => {
              window.location.href = "/projects/4_project/";
            },},{id: "projects-project-5",
          title: 'project 5',
          description: "a project with a background image",
          section: "Projects",handler: () => {
              window.location.href = "/projects/5_project/";
            },},{id: "projects-project-6",
          title: 'project 6',
          description: "a project with no image",
          section: "Projects",handler: () => {
              window.location.href = "/projects/6_project/";
            },},{id: "projects-project-7",
          title: 'project 7',
          description: "with background image",
          section: "Projects",handler: () => {
              window.location.href = "/projects/7_project/";
            },},{id: "projects-project-8",
          title: 'project 8',
          description: "an other project with a background image and giscus comments",
          section: "Projects",handler: () => {
              window.location.href = "/projects/8_project/";
            },},{id: "projects-project-9",
          title: 'project 9',
          description: "another project with an image 🎉",
          section: "Projects",handler: () => {
              window.location.href = "/projects/9_project/";
            },},{
        id: 'social-email',
        title: 'email',
        section: 'Socials',
        handler: () => {
          window.open("mailto:%6A%69%65%71%69%61%6E%67.%77%65%69.%64%65%76@%67%6D%61%69%6C.%63%6F%6D", "_blank");
        },
      },{
        id: 'social-github',
        title: 'GitHub',
        section: 'Socials',
        handler: () => {
          window.open("https://github.com/jq-wei", "_blank");
        },
      },{
        id: 'social-linkedin',
        title: 'LinkedIn',
        section: 'Socials',
        handler: () => {
          window.open("https://www.linkedin.com/in/jieqiang-wei", "_blank");
        },
      },{
        id: 'social-scholar',
        title: 'Google Scholar',
        section: 'Socials',
        handler: () => {
          window.open("https://scholar.google.com/citations?user=5ClEDSoAAAAJ", "_blank");
        },
      },{
        id: 'social-custom_social',
        title: 'Custom_social',
        section: 'Socials',
        handler: () => {
          window.open("https://patents.google.com/?inventor=jieqiang+wei", "_blank");
        },
      },{
      id: 'light-theme',
      title: 'Change theme to light',
      description: 'Change the theme of the site to Light',
      section: 'Theme',
      handler: () => {
        setThemeSetting("light");
      },
    },
    {
      id: 'dark-theme',
      title: 'Change theme to dark',
      description: 'Change the theme of the site to Dark',
      section: 'Theme',
      handler: () => {
        setThemeSetting("dark");
      },
    },
    {
      id: 'system-theme',
      title: 'Use system default theme',
      description: 'Change the theme of the site to System Default',
      section: 'Theme',
      handler: () => {
        setThemeSetting("system");
      },
    },];
